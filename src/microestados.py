"""Microestados de EEG em repouso (A–D) e conectividade por microestado.

Pipeline clássico (Pascual-Marqui et al., 1995; Michel & Koenig, 2018):

1. Referência média e passa-faixa de 2 a 20 Hz.
2. Picos do GFP (desvio-padrão entre eletrodos em cada amostra); picos com GFP extremo
   (> mediana + 5 MAD) são descartados como artefato.
3. K-means modificado, insensível à polaridade, em dois níveis: por gravação (mapas do
   sujeito) e depois sobre todos os mapas individuais de todos os sujeitos, grupos e
   condições (mapas-modelo comuns, para que a comparação entre grupos use os mesmos mapas).
4. Rótulos A–D pelo casamento com topografias canônicas sintéticas (A: eixo direita-frontal
   → esquerda-posterior; B: espelho de A; C: eixo frontal-occipital; D: máximo fronto-central).
5. Retroajuste: cada pico de GFP recebe o mapa de maior |correlação espacial|; cada amostra
   herda o rótulo do pico mais próximo (regra do ponto médio).
6. Parâmetros por classe: cobertura (%), ocorrência (segmentos/s) e duração média (ms).

A conectividade por microestado usa o sinal analítico calculado na gravação contínua (para não
quebrar a fase ao juntar trechos) e só então seleciona as amostras de cada classe.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

CANAIS_19 = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
             "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2")
# ângulo polar a partir de Cz e azimute a partir da frente (graus; positivo = direita)
POSICOES = {"Fp1": (72, -18), "Fp2": (72, 18), "F7": (72, -54), "F8": (72, 54), "T3": (72, -90),
            "T4": (72, 90), "T5": (72, -126), "T6": (72, 126), "O1": (72, -162), "O2": (72, 162),
            "F3": (49, -40), "F4": (49, 40), "C3": (36, -90), "C4": (36, 90), "P3": (49, -140),
            "P4": (49, 140), "Fz": (36, 0), "Cz": (0, 0), "Pz": (36, 180)}
CLASSES = ("A", "B", "C", "D")


def xy(canais=CANAIS_19) -> np.ndarray:
    """Projeção plana (x = direita, y = frente) usada para topografias e mapas canônicos."""
    p = np.radians([POSICOES[c][0] for c in canais])
    a = np.radians([POSICOES[c][1] for c in canais])
    return np.column_stack([np.sin(p) * np.sin(a), np.sin(p) * np.cos(a)])


def mapas_canonicos(canais=CANAIS_19) -> np.ndarray:
    P = xy(canais)
    def eixo(graus):
        u = np.array([np.sin(np.radians(graus)), np.cos(np.radians(graus))])
        return P @ u
    A = eixo(-120)                          # esquerda-posterior × direita-frontal
    B = eixo(120)                           # direita-posterior × esquerda-frontal
    C = eixo(180)                           # occipital × frontal
    D = np.exp(-np.sum((P - np.array([0.0, 0.25])) ** 2, 1) / 0.25)   # fronto-central
    M = np.stack([A, B, C, D])
    M = M - M.mean(1, keepdims=True)
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def preprocessar(x: np.ndarray, sfreq: float, banda=(2.0, 20.0)) -> np.ndarray:
    """(C, T) → referência média e passa-faixa (Butterworth de ordem 4, fase zero)."""
    x = x - x.mean(0, keepdims=True)
    sos = butter(4, [banda[0] / (sfreq / 2), banda[1] / (sfreq / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=1)


def picos_gfp(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = x.std(0)
    i = np.flatnonzero((g[1:-1] > g[:-2]) & (g[1:-1] >= g[2:])) + 1
    med = np.median(g[i])
    mad = np.median(np.abs(g[i] - med)) * 1.4826
    i = i[g[i] <= med + 5 * mad]
    return i, g


def _normalizar(M):
    M = M - M.mean(1, keepdims=True)
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def kmeans_modificado(X: np.ndarray, k: int = 4, n_init: int = 20, max_iter: int = 300,
                      tol: float = 1e-6, rng=None) -> tuple[np.ndarray, np.ndarray, float]:
    """X (n, C) amostras (não normalizadas; a variância pesa como GFP²). Devolve mapas (k, C)
    de norma 1, rótulos (n,) e a variância explicada global (GEV)."""
    rng = np.random.default_rng(rng)
    X = X - X.mean(1, keepdims=True)
    var_tot = np.sum(X ** 2)
    melhor = (None, None, -np.inf)
    for _ in range(n_init):
        M = _normalizar(X[rng.choice(len(X), k, replace=False)])
        gev_ant = -np.inf
        for _ in range(max_iter):
            proj = X @ M.T                                     # (n, k)
            lab = np.argmax(np.abs(proj), 1)
            for j in range(k):
                Xj = X[lab == j]
                if len(Xj) < 2:
                    M[j] = _normalizar(X[rng.integers(len(X))][None])[0]
                    continue
                w, v = np.linalg.eigh(Xj.T @ Xj)
                M[j] = v[:, -1]
            M = _normalizar(M)
            gev = np.sum(np.max(np.abs(X @ M.T), 1) ** 2) / var_tot
            if gev - gev_ant < tol:
                break
            gev_ant = gev
        if gev > melhor[2]:
            melhor = (M.copy(), np.argmax(np.abs(X @ M.T), 1), gev)
    return melhor


def ordenar_por_canonicos(M: np.ndarray, canais=CANAIS_19) -> tuple[np.ndarray, np.ndarray]:
    """Reordena os mapas (k=4) para A, B, C, D pelo casamento de |correlação| com os canônicos;
    acerta a polaridade para correlação positiva. Devolve mapas ordenados e |corr| do casamento."""
    from scipy.optimize import linear_sum_assignment
    can = mapas_canonicos(canais)
    S = np.abs(_normalizar(M) @ can.T)                         # (mapas, canônicos)
    lin, col = linear_sum_assignment(-S)
    ordem = lin[np.argsort(col)]
    out = _normalizar(M)[ordem]
    sinal = np.sign(np.sum(out * can, 1))
    return out * sinal[:, None], S[ordem, np.arange(len(ordem))]


def retroajustar(x: np.ndarray, mapas: np.ndarray) -> tuple[np.ndarray, float]:
    """x (C, T) pré-processado → rótulo por amostra (T,) e GEV da gravação."""
    i, g = picos_gfp(x)
    X = x[:, i].T
    X = X - X.mean(1, keepdims=True)
    proj = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)) @ mapas.T
    lab_p = np.argmax(np.abs(proj), 1)
    corr = np.abs(proj[np.arange(len(i)), lab_p])
    gev = np.sum((g[i] * corr) ** 2) / np.sum(g[i] ** 2)
    meio = (i[1:] + i[:-1]) // 2
    lab = np.empty(x.shape[1], np.int8)
    lab[:meio[0]] = lab_p[0]
    for j in range(1, len(i) - 1):
        lab[meio[j - 1]:meio[j]] = lab_p[j]
    lab[meio[-1]:] = lab_p[-1]
    return lab, float(gev)


def parametros(lab: np.ndarray, sfreq: float, k: int = 4) -> dict[str, float]:
    """Cobertura (%), ocorrência (por s) e duração média (ms) de cada classe."""
    troca = np.flatnonzero(np.diff(lab)) + 1
    inicios = np.r_[0, troca]
    fins = np.r_[troca, len(lab)]
    cls = lab[inicios]
    dur = (fins - inicios) / sfreq
    # segmentos cortados nas bordas não entram na duração média
    miolo = np.ones(len(cls), bool)
    miolo[[0, -1]] = False
    T = len(lab) / sfreq
    out = {}
    for j, nome in enumerate(CLASSES[:k]):
        m = cls == j
        out[f"cobertura_{nome}"] = 100.0 * np.sum(dur[m]) / T
        out[f"ocorrencia_{nome}"] = np.sum(m) / T
        out[f"duracao_{nome}"] = 1000.0 * (dur[m & miolo].mean() if np.any(m & miolo) else np.nan)
    return out


def analitico(x: np.ndarray, sfreq: float, banda: tuple[float, float]) -> np.ndarray:
    """Sinal analítico (C, T) na banda, calculado na gravação contínua."""
    from scipy.signal import hilbert
    sos = butter(4, [banda[0] / (sfreq / 2), banda[1] / (sfreq / 2)], btype="band", output="sos")
    return hilbert(sosfiltfilt(sos, x, axis=1), axis=1)


# ----------------------------------------------------------------------------- grafos por microestado
BANDAS_NO = {"delta": (1.0, 4.0), "teta": (4.0, 8.0), "alfa": (8.0, 13.0), "beta": (13.0, 30.0)}
BANDAS_ARESTA = ("teta", "alfa", "beta")
NOMES_NO = [f"logrel_{b}" for b in BANDAS_NO] + ["log_total"]
NOMES_ARESTA = [f"plv_{b}" for b in BANDAS_ARESTA] + [f"wpli_{b}" for b in BANDAS_ARESTA] + ["pcc"]


def segmentos(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    troca = np.flatnonzero(np.diff(lab)) + 1
    ini = np.r_[0, troca]
    fim = np.r_[troca, len(lab)]
    return ini, fim, lab[ini]


def sacos(lab: np.ndarray, config: str, n_sacos: int, n_amostras: int, rng) -> tuple[list[np.ndarray], int]:
    """Índices de amostras de cada saco (grafo) e quantos sacos distintos havia.

    config 'A'..'D'    segmentos daquela classe, em ordem aleatória, juntados até n_amostras
    config 'qualquer'  segmentos sorteados de qualquer classe, juntados do mesmo jeito (controle
                       para o efeito de juntar trechos não contíguos)
    config 'janela'    janelas contíguas de n_amostras (como no pipeline do ICIT)
    """
    T = len(lab)
    if config == "janela":
        inicios = np.arange(0, T - n_amostras + 1, n_amostras)
        todos = [np.arange(a, a + n_amostras) for a in inicios if lab[a:a + n_amostras].min() >= 0]
    else:
        ini, fim, cls = segmentos(lab)
        if config == "qualquer":
            sel = np.flatnonzero(cls >= 0)          # rótulo < 0 = trecho marcado como artefato
        else:
            sel = np.flatnonzero(cls == CLASSES.index(config))
        sel = rng.permutation(sel)
        todos, atual, n = [], [], 0
        for s in sel:
            atual.append(np.arange(ini[s], fim[s])); n += fim[s] - ini[s]
            if n >= n_amostras:
                todos.append(np.concatenate(atual)[:n_amostras]); atual, n = [], 0
    disponiveis = len(todos)
    if disponiveis == 0:
        return [], 0
    escolha = rng.choice(disponiveis, n_sacos, replace=disponiveis < n_sacos)
    return [todos[i] for i in escolha], disponiveis


def preparar_gravacao(x: np.ndarray, sfreq: float) -> dict[str, np.ndarray]:
    """Sinal analítico em cada banda e o sinal de banda larga, com referência média."""
    x = x - x.mean(0, keepdims=True)
    out = {b: analitico(x, sfreq, f) for b, f in BANDAS_NO.items()}
    out["larga"] = x
    return out


def features_saco(prep: dict[str, np.ndarray], idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Saco de amostras → nós (C, 5) e arestas por par (E, 7)."""
    C = prep["larga"].shape[0]
    iu, ju = np.triu_indices(C, 1)
    pot = np.stack([np.mean(np.abs(prep[b][:, idx]) ** 2, 1) for b in BANDAS_NO], 1)    # (C, 4)
    tot = pot.sum(1, keepdims=True)
    nos = np.column_stack([np.log(pot / tot), np.log(tot[:, 0])])
    arestas = []
    for b in BANDAS_ARESTA:
        z = prep[b][:, idx]
        u = z / np.maximum(np.abs(z), 1e-12)
        arestas.append(np.abs((u[iu] * u[ju].conj()).mean(1)))
    for b in BANDAS_ARESTA:
        z = prep[b][:, idx]
        im = (z[iu] * z[ju].conj()).imag
        arestas.append(np.abs(im.mean(1)) / np.maximum(np.abs(im).mean(1), 1e-20))
    arestas.append(np.corrcoef(prep["larga"][:, idx])[iu, ju])
    return nos.astype(np.float32), np.stack(arestas, 1).astype(np.float32)
