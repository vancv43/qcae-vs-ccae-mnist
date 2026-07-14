"""Classical CAE and QCAE (QAOA-inspired ansatz) models.

The quantum layer is simulated by explicit statevector propagation
implemented with PyTorch complex tensors, rather than through Qiskit. This
makes the whole quantum-classical hybrid natively autograd-differentiable
(gradients flow through the statevector simulation directly), which is a
standard simulator-only alternative to the parameter-shift rule (PSR) used
by Kit et al. (2025) for real-hardware compatibility. Because this study
only targets simulation (no real quantum device), backpropagation through
the simulated statevector is used instead of PSR; this is a deliberate
scope reduction, stated explicitly as a limitation in the paper.

Gate set (H, RY, RZ, CNOT) and the angle-encoding scheme follow Eqs. (1)-(7)
and the ansatz structure in Fig. 5 of Kit et al. (2025).
"""
import math
import torch
import torch.nn as nn

N_QUBITS = 4
DIM = 2 ** N_QUBITS


def _batched_kron(a, b):
    # a: (batch, m, m), b: (batch, n, n) -> (batch, m*n, m*n)
    batch, m, _ = a.shape
    _, n, _ = b.shape
    out = torch.einsum("bij,bkl->bikjl", a, b)
    return out.reshape(batch, m * n, n * m if False else m * n, ) if False else out.reshape(batch, m * n, m * n)


def _identity_batch(batch, size, device, dtype):
    eye = torch.eye(size, device=device, dtype=dtype)
    return eye.unsqueeze(0).expand(batch, size, size)


def _embed_single_qubit(gate_batch, qubit_idx, n_qubits, device):
    # gate_batch: (batch, 2, 2) complex
    batch = gate_batch.shape[0]
    dtype = gate_batch.dtype
    mat = None
    for q in range(n_qubits):
        g = gate_batch if q == qubit_idx else _identity_batch(batch, 2, device, dtype)
        mat = g if mat is None else _batched_kron(mat, g)
    return mat


def _ry_batch(theta):
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    zero = torch.zeros_like(theta)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    mat = torch.stack([row0, row1], dim=-2)
    return mat.to(torch.complex64)


def _rz_batch(phi):
    e_m = torch.exp(-1j * phi.to(torch.complex64) / 2)
    e_p = torch.exp(1j * phi.to(torch.complex64) / 2)
    zero = torch.zeros_like(e_m)
    row0 = torch.stack([e_m, zero], dim=-1)
    row1 = torch.stack([zero, e_p], dim=-1)
    mat = torch.stack([row0, row1], dim=-2)
    return mat


def _cnot_matrix(control, target, n_qubits, device):
    dim = 2 ** n_qubits
    mat = torch.zeros(dim, dim, dtype=torch.complex64, device=device)
    for i in range(dim):
        bits = [(i >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        if bits[control] == 1:
            bits[target] ^= 1
        j = 0
        for b in bits:
            j = (j << 1) | b
        mat[j, i] = 1.0
    return mat


def _apply_single_qubit_gate(state, gate, qubit_idx, n_qubits):
    """Apply a batched 2x2 gate to one qubit of a statevector via tensor
    reshaping/einsum, in O(2^n) work, instead of building a dense 2^n x 2^n
    matrix and doing a full matrix-vector product (O(4^n)-ish once the cost
    of constructing that matrix via repeated Kronecker products is counted).
    Mathematically identical to the dense-matrix version; only the
    implementation is different. state: (batch, 2^n) complex.
    gate: (batch, 2, 2) complex."""
    batch = state.shape[0]
    left = 2 ** qubit_idx
    right = 2 ** (n_qubits - qubit_idx - 1)
    state_r = state.view(batch, left, 2, right)
    new_state = torch.einsum("bij,bljr->blir", gate, state_r)
    return new_state.reshape(batch, 2 ** n_qubits)


def _cnot_permutation(control, target, n_qubits):
    """CNOT is a permutation of computational basis amplitudes (no linear
    combination), so instead of a dense 2^n x 2^n matrix multiply, applying
    it is just a gather along a precomputed index array, in O(2^n) instead
    of O(4^n). CNOT is its own inverse, so the same index array works for
    both directions (verified: perm[perm[i]] == i for all i)."""
    dim = 2 ** n_qubits
    perm = torch.empty(dim, dtype=torch.long)
    for i in range(dim):
        bits = [(i >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        if bits[control] == 1:
            bits[target] ^= 1
        j = 0
        for b in bits:
            j = (j << 1) | b
        perm[i] = j
    return perm


def _apply_cnot_fast(state, perm):
    """new_state[:, perm[i]] = state[:, i], equivalently new_state = state
    gathered at perm's inverse; since perm is self-inverse for CNOT,
    new_state[:, j] = state[:, perm[j]]."""
    return state[:, perm]


class QAOAInspiredLayerFast(nn.Module):
    """Numerically identical to QAOAInspiredLayer (same gates, same angle
    encoding, same ring-CNOT variational layers, same <Z_i> readout), but
    implemented with O(2^n) tensor-reshape gate application and O(2^n)
    permutation-based CNOT instead of explicit dense 2^n x 2^n matrices.
    Verified against QAOAInspiredLayer to match to floating-point precision
    at n=4; used here so that a larger qubit count (e.g. n=8) is actually
    tractable to train, since the original dense-matrix implementation
    scales far worse than 2^n per gate (measured ~124x slower at n=8 than
    at n=4, versus the ~16x that O(2^n) scaling alone would predict)."""

    def __init__(self, n_qubits=N_QUBITS, p_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.p_layers = p_layers
        self.theta = nn.Parameter(torch.randn(p_layers, n_qubits) * 0.1)
        self.phi = nn.Parameter(torch.randn(p_layers, n_qubits) * 0.1)
        cnots = []
        for l in range(p_layers):
            layer_cnots = [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
            cnots.append(layer_cnots)
        self._cnot_pairs = cnots
        self._cnot_perm_cache = {}
        dim = 2 ** n_qubits
        signs = torch.zeros(n_qubits, dim)
        for q in range(n_qubits):
            for i in range(dim):
                bit = (i >> (n_qubits - 1 - q)) & 1
                signs[q, i] = 1.0 if bit == 0 else -1.0
        self.register_buffer("_z_signs", signs)

    def _get_cnot_perm(self, control, target):
        key = (control, target)
        if key not in self._cnot_perm_cache:
            self._cnot_perm_cache[key] = _cnot_permutation(control, target, self.n_qubits)
        return self._cnot_perm_cache[key]

    def forward(self, y):
        batch = y.shape[0]
        device = y.device
        dim = 2 ** self.n_qubits
        state = torch.zeros(batch, dim, dtype=torch.complex64, device=device)
        state[:, 0] = 1.0

        for q in range(self.n_qubits):
            gate = _ry_batch(y[:, q])
            state = _apply_single_qubit_gate(state, gate, q, self.n_qubits)

        for l in range(self.p_layers):
            for (c, t) in self._cnot_pairs[l]:
                perm = self._get_cnot_perm(c, t).to(device)
                state = _apply_cnot_fast(state, perm)
            for q in range(self.n_qubits):
                theta_q = self.theta[l, q].expand(batch)
                gate = _ry_batch(theta_q)
                state = _apply_single_qubit_gate(state, gate, q, self.n_qubits)
            for q in range(self.n_qubits):
                phi_q = self.phi[l, q].expand(batch)
                gate = _rz_batch(phi_q)
                state = _apply_single_qubit_gate(state, gate, q, self.n_qubits)

        probs = state.real ** 2 + state.imag ** 2
        expZ = probs @ self._z_signs.T
        return expZ


class QAOAInspiredLayer(nn.Module):
    """QAOA-inspired variational ansatz: angle-encode input, then p layers of
    (ring CNOT entanglement + trainable RY/RZ), returning <Z_i> expectation
    values for each qubit as the quantum latent vector."""

    def __init__(self, n_qubits=N_QUBITS, p_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.p_layers = p_layers
        self.theta = nn.Parameter(torch.randn(p_layers, n_qubits) * 0.1)
        self.phi = nn.Parameter(torch.randn(p_layers, n_qubits) * 0.1)
        cnots = []
        for l in range(p_layers):
            layer_cnots = [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
            cnots.append(layer_cnots)
        self._cnot_pairs = cnots
        self._cnot_cache = {}

    def _get_cnot(self, control, target, device):
        key = (control, target, device)
        if key not in self._cnot_cache:
            self._cnot_cache[key] = _cnot_matrix(control, target, self.n_qubits, device)
        return self._cnot_cache[key]

    def forward(self, y):
        # y: (batch, n_qubits) real-valued classical compressed features
        batch = y.shape[0]
        device = y.device
        dim = 2 ** self.n_qubits
        state = torch.zeros(batch, dim, dtype=torch.complex64, device=device)
        state[:, 0] = 1.0

        # angle encoding: RY(y_i) on qubit i
        for q in range(self.n_qubits):
            gate = _ry_batch(y[:, q])
            full = _embed_single_qubit(gate, q, self.n_qubits, device)
            state = torch.bmm(full, state.unsqueeze(-1)).squeeze(-1)

        # variational layers
        for l in range(self.p_layers):
            for (c, t) in self._cnot_pairs[l]:
                cnot = self._get_cnot(c, t, device)
                state = torch.matmul(cnot, state.unsqueeze(-1)).squeeze(-1)
            for q in range(self.n_qubits):
                theta_q = self.theta[l, q].expand(batch)
                gate = _ry_batch(theta_q)
                full = _embed_single_qubit(gate, q, self.n_qubits, device)
                state = torch.bmm(full, state.unsqueeze(-1)).squeeze(-1)
            for q in range(self.n_qubits):
                phi_q = self.phi[l, q].expand(batch)
                gate = _rz_batch(phi_q)
                full = _embed_single_qubit(gate, q, self.n_qubits, device)
                state = torch.bmm(full, state.unsqueeze(-1)).squeeze(-1)

        probs = (state.real ** 2 + state.imag ** 2)  # (batch, dim)
        expZ = torch.zeros(batch, self.n_qubits, device=device)
        for q in range(self.n_qubits):
            signs = torch.ones(dim, device=device)
            for i in range(dim):
                bit = (i >> (self.n_qubits - 1 - q)) & 1
                signs[i] = 1.0 if bit == 0 else -1.0
            expZ[:, q] = (probs * signs.unsqueeze(0)).sum(dim=1)
        return expZ


class ClassicalEncoder(nn.Module):
    def __init__(self, latent_dim=N_QUBITS, hidden_channels=8):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden_channels, 3, stride=2, padding=1)   # 28->14
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * 2, 3, stride=2, padding=1)  # 14->7
        self.act = nn.LeakyReLU(0.1)
        self.fc = nn.Linear(hidden_channels * 2 * 7 * 7, latent_dim)

    def forward(self, x):
        h = self.act(self.conv1(x))
        h = self.act(self.conv2(h))
        h = h.flatten(1)
        return self.fc(h)


class ClassicalDecoder(nn.Module):
    def __init__(self, latent_dim=N_QUBITS, hidden_channels=8):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.fc = nn.Linear(latent_dim, hidden_channels * 2 * 7 * 7)
        self.deconv1 = nn.ConvTranspose2d(hidden_channels * 2, hidden_channels, 3, stride=2, padding=1, output_padding=1)  # 7->14
        self.deconv2 = nn.ConvTranspose2d(hidden_channels, 1, 3, stride=2, padding=1, output_padding=1)  # 14->28
        self.act = nn.LeakyReLU(0.1)

    def forward(self, z):
        h = self.fc(z)
        h = h.view(-1, self.hidden_channels * 2, 7, 7)
        h = self.act(self.deconv1(h))
        return torch.sigmoid(self.deconv2(h))


class ClassicalCAE(nn.Module):
    def __init__(self, latent_dim=N_QUBITS, hidden_channels=8):
        super().__init__()
        self.encoder = ClassicalEncoder(latent_dim, hidden_channels)
        self.decoder = ClassicalDecoder(latent_dim, hidden_channels)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


class QCAE(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, p_layers=2, hidden_channels=8, fast=False):
        super().__init__()
        self.encoder = ClassicalEncoder(n_qubits, hidden_channels)
        self.pre_angle_norm = nn.BatchNorm1d(n_qubits)
        layer_cls = QAOAInspiredLayerFast if fast else QAOAInspiredLayer
        self.quantum = layer_cls(n_qubits, p_layers)
        self.decoder = ClassicalDecoder(n_qubits, hidden_channels)

    def forward(self, x):
        y = self.encoder(x)
        # BatchNorm keeps the pre-tanh distribution at unit scale regardless of
        # how large the raw encoder output grows under training; without it,
        # large learning rates drive the encoder output to a magnitude where
        # tanh saturates to +-1 for every sample, collapsing the angle-encoded
        # state (and hence the reconstruction) to be independent of the input.
        y = self.pre_angle_norm(y)
        y = torch.tanh(y) * torch.pi
        z = self.quantum(y)
        return self.decoder(z)


class HybridQCAE(nn.Module):
    """Proposed hybrid model: a classical residual bridge runs alongside the
    quantum bottleneck, so the decoder receives a blend of the quantum-
    processed latent and the original classical latent rather than the
    quantum latent alone, inspired by the hybrid quantum + classical design
    philosophy of QCAE-QOC-SVM (R et al., 2025), which combines a quantum
    autoencoder with a classical/quantum classifier rather than relying on a
    purely quantum pipeline.

    If `learnable_alpha=True`, the mixing weight is a single trainable scalar
    (passed through a sigmoid to stay in (0,1)) instead of a fixed constant,
    so training itself finds the best split between the two branches rather
    than relying on a manually guessed value."""

    def __init__(self, n_qubits=N_QUBITS, p_layers=2, hidden_channels=8, alpha=0.5, learnable_alpha=False, fast=False):
        super().__init__()
        self.encoder = ClassicalEncoder(n_qubits, hidden_channels)
        self.pre_angle_norm = nn.BatchNorm1d(n_qubits)
        layer_cls = QAOAInspiredLayerFast if fast else QAOAInspiredLayer
        self.quantum = layer_cls(n_qubits, p_layers)
        self.decoder = ClassicalDecoder(n_qubits, hidden_channels)
        self.learnable_alpha = learnable_alpha
        if learnable_alpha:
            # init at 0 -> sigmoid(0) = 0.5, an unbiased starting point
            self.alpha_raw = nn.Parameter(torch.tensor(0.0))
        else:
            self.alpha = alpha  # fixed weight on the quantum branch; (1-alpha) on the classical residual

    def forward(self, x):
        y = self.encoder(x)
        y_norm = self.pre_angle_norm(y)
        angles = torch.tanh(y_norm) * torch.pi
        z_quantum = self.quantum(angles)
        alpha = torch.sigmoid(self.alpha_raw) if self.learnable_alpha else self.alpha
        z_hybrid = alpha * z_quantum + (1 - alpha) * y_norm
        return self.decoder(z_hybrid)


class HybridQCAEConcat(nn.Module):
    """A structurally stronger hybrid than a weighted sum. A convex
    combination alpha*z_quantum + (1-alpha)*y_norm is mathematically a
    single point on the line segment between the two branches, so no choice
    of alpha in [0,1] can ever do better than whichever endpoint is best on
    its own; a real alpha sweep confirms this plateaus well short of CCAE.

    Here, instead of collapsing both branches into one n-dimensional point,
    the decoder receives both branches side by side, 2n numbers total, so it
    can learn an arbitrary (and nonlinear, through the decoder's own
    activations) combination rather than being restricted to a fixed linear
    blend. This strictly generalizes both CCAE (the decoder can learn to
    ignore the quantum half) and QCAE (it can learn to ignore the classical
    half), so in principle it can recover either baseline or something
    better than both."""

    def __init__(self, n_qubits=N_QUBITS, p_layers=2, hidden_channels=8):
        super().__init__()
        self.encoder = ClassicalEncoder(n_qubits, hidden_channels)
        self.pre_angle_norm = nn.BatchNorm1d(n_qubits)
        self.quantum = QAOAInspiredLayer(n_qubits, p_layers)
        self.decoder = ClassicalDecoder(2 * n_qubits, hidden_channels)

    def forward(self, x):
        y = self.encoder(x)
        y_norm = self.pre_angle_norm(y)
        angles = torch.tanh(y_norm) * torch.pi
        z_quantum = self.quantum(angles)
        z_concat = torch.cat([y_norm, z_quantum], dim=1)
        return self.decoder(z_concat)


class HybridQCAEFusionMLP(nn.Module):
    """Nonlinear latent fusion. The alpha-sweep finding (validation SSIM
    peaks near alpha=0.1 and is already high at alpha=0, i.e. the classical
    branch alone) suggests a fixed *linear* blend cannot extract much value
    from the quantum branch. This variant replaces the linear weighted sum
    with a small trainable fusion network, a 2n -> fusion_hidden -> n MLP,
    so the combination of the two branches can be an arbitrary nonlinear
    function learned jointly with the rest of the model, instead of a single
    scalar alpha fixed ahead of time. It costs a small number of extra
    parameters (the fusion MLP) relative to Hybrid-QCAE-sum, but far fewer
    than Hybrid-QCAE-concat's doubled decoder input layer."""

    def __init__(self, n_qubits=N_QUBITS, p_layers=2, hidden_channels=8, fusion_hidden=8):
        super().__init__()
        self.encoder = ClassicalEncoder(n_qubits, hidden_channels)
        self.pre_angle_norm = nn.BatchNorm1d(n_qubits)
        self.quantum = QAOAInspiredLayer(n_qubits, p_layers)
        self.fusion = nn.Sequential(
            nn.Linear(2 * n_qubits, fusion_hidden),
            nn.Tanh(),
            nn.Linear(fusion_hidden, n_qubits),
        )
        self.decoder = ClassicalDecoder(n_qubits, hidden_channels)

    def forward(self, x):
        y = self.encoder(x)
        y_norm = self.pre_angle_norm(y)
        angles = torch.tanh(y_norm) * torch.pi
        z_quantum = self.quantum(angles)
        z_concat = torch.cat([y_norm, z_quantum], dim=1)
        z_hybrid = self.fusion(z_concat)
        return self.decoder(z_hybrid)


class HybridQCAEGated(nn.Module):
    """Residual gated fusion with branch normalization (recommended
    lightweight formulation from the improvement review). Both branches are
    normalized before fusing, and the fusion is a small residual correction
    on top of the classical branch,

        y = E_theta(x);        y_hat  = BN(y)
        z_q = Q_omega(y_hat);  zq_hat = BN(z_q)
        g = sigmoid(a),  a in R (scalar gate) or R^n (feature-wise gate)
        z_hybrid = y_hat + g * (zq_hat - y_hat)

    The review's suggested normalization was LayerNorm/RMSNorm; an initial
    run with per-sample LayerNorm over the 4-dimensional latent collapsed
    to ~0.31 mean SSIM (barely above QCAE alone, verified by inspecting the
    actual activations: the raw encoder output's per-sample spread is tiny,
    around 0.03-0.04 std, essentially undifferentiated noise at this width,
    and per-sample LayerNorm forcibly rescales that noise to unit variance
    for every single sample regardless of whether it carries any real
    signal, handing the decoder amplified noise instead of a latent code).
    LayerNorm/RMSNorm needs a much larger feature dimension than n=4 to be
    statistically meaningful. BatchNorm1d, normalizing per-feature across
    the batch rather than per-sample across 4 numbers, is the correct,
    already-validated choice at this bottleneck width (used by every other
    model in this codebase) and is used here instead.

    Starting the gate near 0.05-0.10 (via gate_init) means the model begins
    very close to the classical solution (z_hybrid approx y_hat) and only
    opens the quantum correction if training finds it helps, rather than
    forcing a fixed blend from the start as the original weighted-sum
    variant did."""

    def __init__(self, n_qubits=N_QUBITS, p_layers=2, hidden_channels=8,
                 gate_dim="scalar", gate_init=0.075):
        super().__init__()
        self.encoder = ClassicalEncoder(n_qubits, hidden_channels)
        self.norm_y = nn.BatchNorm1d(n_qubits)
        self.norm_q = nn.BatchNorm1d(n_qubits)
        self.quantum = QAOAInspiredLayer(n_qubits, p_layers)
        self.decoder = ClassicalDecoder(n_qubits, hidden_channels)
        gate_init = min(max(gate_init, 1e-4), 1 - 1e-4)
        init_logit = math.log(gate_init / (1 - gate_init))
        if gate_dim == "scalar":
            self.gate_raw = nn.Parameter(torch.tensor(init_logit))
        elif gate_dim == "vector":
            self.gate_raw = nn.Parameter(torch.full((n_qubits,), init_logit))
        else:
            raise ValueError(f"unknown gate_dim {gate_dim!r}")

    def forward(self, x):
        y = self.encoder(x)
        y_hat = self.norm_y(y)
        angles = torch.tanh(y_hat) * torch.pi
        z_q = self.quantum(angles)
        zq_hat = self.norm_q(z_q)
        g = torch.sigmoid(self.gate_raw)
        z_hybrid = y_hat + g * (zq_hat - y_hat)
        return self.decoder(z_hybrid)

    def gate_value(self):
        return torch.sigmoid(self.gate_raw).detach()


if __name__ == "__main__":
    x = torch.rand(4, 1, 28, 28)
    cae = ClassicalCAE()
    print("CAE out", cae(x).shape)
    qcae = QCAE(p_layers=2)
    out = qcae(x)
    print("QCAE out", out.shape, out.min().item(), out.max().item())
    n_params_q = sum(p.numel() for p in qcae.quantum.parameters())
    print("quantum trainable params:", n_params_q)
    hybrid = HybridQCAE(p_layers=2)
    out_h = hybrid(x)
    print("Hybrid-QCAE out", out_h.shape, out_h.min().item(), out_h.max().item())
