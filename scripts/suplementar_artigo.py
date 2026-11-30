"""Tabelas suplementares do manuscrito, em inglês, montadas a partir dos resumos já gravados em runs/.

    python -m scripts.suplementar_artigo

Não recalcula nada: lê as tabelas dos resumo.md, traduz os rótulos e grava runs/_artigo/supplementary_tables.md.
Também copia o texto das seções suplementares (scripts/suplementar_texto.md) para runs/_artigo/supplementary_text.md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "_artigo"

PARAM = {"cobertura": "Coverage", "ocorrencia": "Occurrence", "ocorrência": "Occurrence", "duracao": "Duration", "duração": "Duration"}
CONFIG = {"qualquer": "Any state", "janela": "Contiguous windows", "base": "Baseline window", "tudo": "Whole window"}
VARIANTE = {"base": "Main analysis (k = 4)", "k5": "k = 5", "k6": "k = 6", "1-40Hz": "1 to 40 Hz filter",
            "suavizado": "Temporal smoothing", "amostra": "Sample-wise backfitting"}
ANALISE = {"mapas do ASEEG em todas as coortes": "ASEEG templates in all cohorts", "ASEEG de olhos abertos": "ASEEG with eyes-open recordings",
           "sem os adolescentes (16 canais)": "Without the adolescent cohort"}


ENTRADA = {"só olhos fechados": "Eyes closed only", "só olhos abertos": "Eyes open only", "reatividade (EO − EC)": "Reactivity (EO minus EC)",
           "EC e EO concatenados": "Both conditions concatenated"}


def tabela(arquivo: Path, titulo: str, n: int = 0) -> list[list[str]]:
    """Linhas (sem cabeçalho) da n-ésima tabela depois do título que contém `titulo`."""
    L = arquivo.read_text(encoding="utf-8").split("\n")
    i = next(k for k, l in enumerate(L) if titulo in l)
    achadas, atual = [], []
    for l in L[i + 1:]:
        if l.startswith("|"):
            atual.append([c.strip() for c in l.strip().strip("|").split("|")])
        elif atual:
            achadas.append(atual); atual = []
            if len(achadas) > n:
                break
        elif l.startswith("#") and achadas:
            break
    if atual:
        achadas.append(atual)
    return achadas[n][2:]


def num(s: str) -> str:
    """Menos tipográfico e p pequeno legível."""
    s = re.sub(r"\b0\.0000\b", "<0.0001", s)
    s = s.replace(" a ", " to ")
    s = re.sub(r"(?<![\w.])-(?=\d)", "−", s)
    return re.sub(r"[−+](0\.0+)(?!\d)", r"\1", s)            # sem zero com sinal


def par(s: str) -> str:
    m, c = s.replace("_", " ").split()
    return f"{PARAM[m]} {c}"


def md(cab: list[str], linhas: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(cab) + " |", "|" + " --- |" * len(cab)] + ["| " + " | ".join(l) + " |" for l in linhas])


def main():
    r = ROOT / "runs"
    S = []

    S.append("## Table S1. Microstate parameters by group within each condition (ASEEG)\n")
    S.append("Mean ± SD. Coverage in %, occurrence per second, duration in ms. d is patients minus controls. p is adjusted for age and sex; "
             "q is the false discovery rate over the 24 tests.\n")
    t = tabela(r / "_microestados_aseeg" / "resumo.md", "## Paciente × controle")
    S.append(md(["Parameter", "Condition", "Controls", "Patients", "d", "p", "q"],
                [[par(l[0]), {"EC": "Eyes closed", "EO": "Eyes open"}[l[1]]] + [num(x) for x in l[2:]] for l in t]))

    S.append("\n## Table S2. Robustness of the group difference in the change from eyes closed to eyes open (ASEEG)\n")
    S.append("Each cell: d (permutation p; family-wise corrected p by the maximum statistic over the 12 parameters of the variant). "
             "d is patients minus controls. Explained variance is that of backfitting, eyes closed / eyes open.\n")
    t = tabela(r / "_microestados_robustez" / "resumo.md", "## Interação")
    linhas = []
    for l in t:
        nome = l[0].split(" (")[0]
        linhas.append([VARIANTE[nome], l[1]] + [num(x) for x in l[2:]])
    S.append(md(["Variant", "Explained variance", "Coverage B", "Occurrence B", "Duration B", "Coverage A", "Occurrence A", "Duration A"], linhas))

    S.append("\n## Table S3. Classification by microstate class: graph attention network and logistic baseline\n")
    S.append("First analysis, with templates estimated from all participants of each dataset before cross-validation (Supplementary Section 1). For ASEEG, the analysis of the article, with templates estimated in the training folds and the 97 participants "
             "with both conditions, is in Table 4 of the article. "
             "AUC as mean ± SD over the five repetitions (resting cohorts) or over the 25 folds (task). Differences are paired by fold, "
             "with the p-value of the corrected resampled t-test.\n")
    ase = "_microestados_gat" if (r / "_microestados_gat" / "resumo.md").exists() else "_microestados_gat_gpu"
    for nome, pasta, cond in (("ASEEG, eyes closed", ase, "EC"), ("ASEEG, eyes open", ase, "EO"),
                              ("Warsaw, eyes closed", "_microestados_gat_olejarczyk", "EC"), ("Pittsburgh, eyes open", "_microestados_gat_pittsburgh", "EO")):
        t = tabela(r / pasta / "resumo.md", f"### {cond}")
        S.append(f"\n**{nome}**\n")
        S.append(md(["Graphs from", "Network", "Logistic", "Network minus any state (p)", "Network minus logistic (p)"],
                    [[CONFIG.get(l[0], f"Class {l[0]}")] + [num(x) for x in l[1:]] for l in t]))
    t = tabela(r / "_erp_microestados" / "resumo.md", "## E2: GAT")
    S.append("\n**Button-tone task, press-plus-tone condition**\n")
    S.append(md(["Graphs from", "Window (ms)", "Samples", "Network", "Network vs chance (p)", "Logistic", "Network minus baseline window (p)"],
                [[CONFIG.get(l[0], l[0])] + [num(x) for x in l[1:]] for l in t]))

    S.append("\n## Table S4. Meta-analysis of microstate parameters across five cohorts\n")
    S.append("Hedges' g, patients minus controls, by cohort, and random-effects estimates with 95% confidence intervals. Established illness: "
             "ASEEG, Warsaw and Budapest. Early course: Moscow and Pittsburgh. The last column tests the difference between stages.\n")
    cab = ["Parameter", "ASEEG", "Warsaw", "Budapest", "Moscow", "Pittsburgh", "Established illness", "Early course", "All cohorts", "I² (all)", "Between stages"]
    for sub, chave in (("Primary outcomes", "## Desfechos primários"), ("Secondary outcomes", "## Desfechos secundários"),
                       ("Other parameters (descriptive)", "## Demais parâmetros")):
        t = tabela(r / "_microestados_meta" / "resumo.md", chave)
        S.append(f"\n**{sub}**\n")
        S.append(md(cab, [[par(l[0])] + [num(x) for x in l[1:]] for l in t]))
    t = tabela(r / "_microestados_meta" / "resumo.md", "## Sensibilidades")
    S.append("\n**Sensitivity analyses for the primary outcomes**\n")
    S.append(md(["Analysis", "Parameter", "Established illness", "Early course", "All cohorts", "Between stages"],
                [[ANALISE[l[0]], par(l[1])] + [num(x) for x in l[2:]] for l in t]))

    S.append("\n## Table S5. Reactivity graphs by microstate class (ASEEG)\n")
    S.append("First analysis, with templates estimated from all participants of each dataset before cross-validation (Supplementary Section 1). The values with templates estimated in the training folds are in Table S9. "
             "AUC as mean ± SD over the 25 folds, with the p-value against chance (corrected resampled t-test). Graphs contain the difference "
             "between eyes-open and eyes-closed features, computed from samples of one class.\n")
    t = tabela(r / "_microestados_reatividade" / "resumo.md", "## Secundário (b)")
    S.append(md(["Graphs from", "Network", "p", "Logistic", "p"], [[CONFIG.get(l[0], f"Class {l[0]}")] + [num(x) for x in l[1:]] for l in t]))

    aj = r / "_microestados_gat_ajuste" / "resumo.md"
    if aj.exists():
        S.append("\n## Table S6. Hyperparameter tuning of the graph attention network by nested cross-validation (ASEEG)\n")
        S.append("Post hoc sensitivity analysis, run with the first protocol (templates of all participants; Supplementary Section 1). The outer folds are those of Table 3. Within each outer training set, a 3-fold "
                 "cross-validation selected one of ten configurations fixed beforehand by its mean participant-level AUC; the selected "
                 "configuration was retrained on the whole training set. Configuration 1 is the network used in the main analyses. "
                 "Averaging m consecutive 2-s graphs gives 16/m graphs per participant.\n")
        S.append("**Configurations**\n")
        t = tabela(aj, "## Configurações")
        S.append(md(["Configuration", "Graphs averaged (m)", "Hidden units", "Layers", "Dropout", "Weight decay", "Learning rate", "Epochs", "Batch size"],
                    [[str(i + 1)] + [l[1]] + l[3:] for i, l in enumerate(t)]))
        S.append("\n**AUC (mean ± SD over the 25 outer folds) and paired differences (corrected resampled t-test)**\n")
        t = tabela(aj, "## Resultado")
        S.append(md(["Input", "Fixed network", "Tuned network", "Logistic regression", "Tuned − fixed (p)", "Tuned − logistic (p)", "Tuned vs chance, p"],
                    [[ENTRADA[l[0]]] + [num(x) for x in l[1:7]] for l in t]))
        S.append("\n**Number of outer folds in which each configuration was selected**\n")
        t = tabela(aj, "## Configuração escolhida")
        nc = len(t[0]) - 4
        S.append(md(["Input"] + [str(i + 1) for i in range(nc)] + ["m = 1", "m = 4", "m = 16"], [[ENTRADA[l[0]]] + l[1:] for l in t]))

        txt = aj.read_text(encoding="utf-8")
        tem_classes = "## Reatividade por microestado com a nova camada" in txt
        c = re.search(r"Sensoriais \(A, B\) − \(C, D\), nova camada: ΔAUC = ([+-]\d\.\d+), p = (\d\.\d+)", txt)
        S.append("\n## Table S7. Source of the advantage of the linear model, and an attention layer that passes edge features in the messages (ASEEG)\n")
        S.append("Post hoc analyses on the folds of Table 3, run with the first protocol (templates of all participants; Supplementary Section 1). AUC as mean ± SD over the 25 folds; paired differences with the corrected resampled "
                 "t-test. (a) Logistic regression on subsets of the participant-level features, with the number of features in parentheses; node "
                 "strength is the mean of each edge feature over the edges of an electrode. (b) The fixed network with the GATv2 layers replaced by "
                 "graph transformer layers (Shi et al., 2021), in which edge features enter the messages as well as the attention coefficients; all "
                 "other settings unchanged, no tuning; with five node and seven edge features, 29,178 parameters against 25,082."
                 + (" (c) Reactivity graphs computed from samples of one microstate class, as in Table S5, with the new layer."
                    + (f" Sensory classes (A, B) minus classes C and D with the new layer: ΔAUC = {num(c.group(1))}, p = {c.group(2)}." if c else "")
                    if tem_classes else "")
                 + (" (d) A second architectural attempt: the network of (b) with a linear layer added to the output, which reads the edge "
                    "features of the graph directly (standardized per connection and feature with training-fold statistics; dropout 0.3; "
                    "weights initialized at zero) and adds its output to the logits; no tuning; 31,574 parameters."
                    if "## Segunda tentativa: leitura linear das conexões na saída" in txt else "") + "\n")
        S.append("**(a) Logistic regression on subsets of features**\n")
        t = tabela(aj, "## Diagnóstico")
        S.append(md(["Input", "Node and edge features", "Node features only", "Edge features only", "Node features and node strength"],
                    [[ENTRADA[l[0]]] + [num(re.sub(r"; 25/25\)", ")", x)) for x in l[1:]] for l in t]))
        S.append("\n**(b) Network with edge features in the messages**\n")
        t = tabela(aj, "## Outra camada")
        S.append(md(["Input", "GATv2 layers", "New layers", "Logistic regression", "New − GATv2 (p)", "New − logistic (p)", "New vs chance, p"],
                    [[ENTRADA[l[0]]] + [num(x) for x in l[1:7]] for l in t]))
        if tem_classes:
            S.append("\n**(c) Reactivity graphs by microstate class**\n")
            t = tabela(aj, "## Reatividade por microestado com a nova camada")
            S.append(md(["Graphs from", "GATv2 layers", "New layers", "Logistic regression", "New layers: class − any state (p)", "New − GATv2 (p)"],
                        [[CONFIG.get(l[0], f"Class {l[0]}")] + [num(x) for x in l[1:]] for l in t]))
        if "## Segunda tentativa: leitura linear das conexões na saída" in txt:
            S.append("\n**(d) Network of (b) with a linear readout of the edge features**\n")
            t = tabela(aj, "## Segunda tentativa: leitura linear das conexões na saída")
            S.append(md(["Input", "New layers", "With readout", "Logistic", "Readout − new (p)",
                         "Readout − logistic (p)", "Readout − GATv2 (p)"],
                        [[ENTRADA[l[0]], num(l[2]), num(l[3]), num(l[4]), num(l[5]), num(l[6]), num(l[7])] for l in t]))

    if aj.exists() and "## Análises por microestado com a nova camada" in aj.read_text(encoding="utf-8"):
        txt = aj.read_text(encoding="utf-8")
        bases = {"ASEEG, olhos fechados": "ASEEG, eyes closed", "ASEEG, olhos abertos": "ASEEG, eyes open",
                 "Varsóvia, olhos fechados": "Warsaw, eyes closed", "Pittsburgh, olhos abertos": "Pittsburgh, eyes open",
                 "Tarefa do botão, condição 1": "Button-tone task, press-plus-tone condition"}
        S.append("\n## Table S8. Microstate-resolved classification and saliency with the new attention layer\n")
        S.append("Post hoc analysis, run with the first protocol (templates of all participants; Supplementary Section 1). The analyses of Table S3 and the saliency analyses were repeated with graph transformer layers "
                 "(Shi et al., 2021) in place of the GATv2 layers; participants, input files, folds, random seeds, logistic baseline and "
                 "saliency computation were unchanged. Resting cohorts: AUC as mean ± SD over the five repetitions. Task: AUC as mean ± SD "
                 "over the 25 folds. Differences are paired by fold (corrected resampled t-test). Last part: mean of the diagonal of the "
                 "correlation matrix between the saliency profile of the model of each class and the topography of the same class; in "
                 "parentheses, the mean of the off-diagonal cells and the permutation p-value (24 permutations; the smallest attainable p "
                 "is 0.042).\n")
        cab = ["Graphs from", "GATv2 layers", "New layers", "Logistic regression", "New layers: class − any state (p)", "New − GATv2 (p)", "New − logistic (p)"]
        letras = iter("abcdefgh")
        primeiro = True
        for pt, en in bases.items():
            n = re.search(rf"### {re.escape(pt)} \((\d+) sujeitos\)", txt)
            if not n:
                continue
            S.append(("" if primeiro else "\n") + f"**({next(letras)}) {en} (n = {n.group(1)})**\n")
            primeiro = False
            t = tabela(aj, f"### {pt} (")
            if pt.startswith("Tarefa"):
                S.append(md(["Graphs from", "GATv2 layers", "New layers", "Logistic regression", "New layers vs chance (p)",
                             "New layers: graph − baseline window (p)", "New − GATv2 (p)"],
                            [[CONFIG.get(l[0], l[0])] + [num(x) for x in l[1:]] for l in t]))
            else:
                S.append(md(cab, [[CONFIG.get(l[0], f"Class {l[0]}")] + [num(x) for x in l[1:]] for l in t]))
        S.append(f"\n**({next(letras)}) Saliency and microstate topography**\n")
        t = tabela(aj, "### Saliência × mapas de microestado")
        S.append(md(["Dataset", "Network", "GATv2 layers", "New layers"],
                    [[bases[l[0]], {"pesos aleatórios": "Random weights", "treinada": "Trained"}[l[1]]] + [num(x) for x in l[2:]] for l in t]))

    # ---- S9: controle de vazamento (templates aninhados e grafos sem templates) --------------------------------
    vz = ROOT / "runs" / "_microestados_vazamento"
    if (vz / "fold_24.json").exists():
        import csv
        import json
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import RepeatedStratifiedKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from scripts.microestados_gat import nb_ttest
        from scripts.microestados_reatividade import aucs
        from scripts.microestados_reatividade import PARAMS
        z = np.load(vz / "individuais.npz")
        comuns, yv = [str(v) for v in z["comuns"]], z["y"].astype(int)
        n = len(yv)
        Fs = [json.loads((vz / f"fold_{k:02d}.json").read_text(encoding="utf-8")) for k in range(25)]
        ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
        dp = lambda d: num("%+.3f (%.3f)" % nb_ttest(np.asarray(d), n * 0.8, n * 0.2))
        base = ROOT / "runs" / "_microestados_gat_reatividade"
        S.append("\n## Table S9. Template protocol in the classification analyses (ASEEG)\n")
        S.append("In the article, the templates of the classification and saliency analyses are estimated in each cross-validation fold "
                 "from the training participants only and applied to training and test recordings (nested templates). In our first "
                 "analysis the templates were estimated from all participants before cross-validation. This table compares the two "
                 "protocols. In the column headings, \"all\" stands for the templates of all participants and \"nested\" for the nested "
                 "templates. 97 participants with both conditions; the same 25 folds in every analysis. AUC as mean ± SD over the 25 folds; "
                 "differences are paired by fold (corrected resampled t-test). Differences between the two protocols include, besides the "
                 "templates, a new random draw of the graphs and of the network training: the first analysis drew the graphs once, and the "
                 "nested analysis draws them again in each fold. Part (e) repeats the new draws with the templates of all participants, for "
                 "the logistic baseline, so that the two effects can be separated."
                 + ((" In parts (c) and (e), the logistic baseline chooses its regularization by a single-level inner cross-validation in both "
                     "protocols, so that they are comparable. In the article, the templates are also re-estimated inside the inner partitions; "
                     "with that procedure the logistic AUC for classes A to D is "
                     + ", ".join(f"{_J['reat_classe'][c]['log'][0]:.3f}" for c in "ABCD") + ", and the nested logistic values of part (f) "
                     "were obtained in this way.") if (_J := (json.loads((ROOT / "runs" / "_microestados_aninhado" / "resumo.json").read_text(encoding="utf-8"))
                                                              if (ROOT / "runs" / "_microestados_aninhado" / "resumo.json").exists() else None)) else "")
                 + "\n")
        C = np.array([f["corr"] for f in Fs])
        S.append("**(a) Templates of each fold against the templates of all participants (absolute spatial correlation)**\n")
        S.append(md(["Class", "Mean over the 25 folds", "Lowest fold"], [[cl, f"{C[:, j].mean():.4f}", f"{C[:, j].min():.4f}"] for j, cl in enumerate("ABCD")]))
        ct = np.array([f["conc_teste"] for f in Fs]); cm = np.array([f["conc_teste_min"] for f in Fs]); ctr = np.array([f["conc_treino"] for f in Fs])
        S.append("\n**(b) Samples that receive the same microstate label with both sets of templates**\n")
        S.append(md(["Participants", "Mean over the 25 folds", "Lowest fold", "Lowest recording"],
                    [["Test", f"{100 * ct.mean():.1f}%", f"{100 * ct.min():.1f}%", f"{100 * cm.min():.1f}%"],
                     ["Training", f"{100 * ctr.mean():.1f}%", f"{100 * ctr.min():.1f}%", "—"]]))
        S.append("\n**(c) Reactivity graphs by microstate class**\n")
        lin = []
        for cl in "ABCD":
            l = [f"Class {cl}"]
            for mod in ("gat", "logreg"):
                o = aucs(base, "REAT", cl, mod); v = np.array([f["auc"][cl][mod] for f in Fs])
                l += [ms(o), ms(v), dp(v - o)]
            lin.append(l)
        l = ["Mean of the four classes"]
        for mod in ("gat", "logreg"):
            o = np.mean([aucs(base, "REAT", cl, mod) for cl in "ABCD"], 0); v = np.mean([[f["auc"][cl][mod] for f in Fs] for cl in "ABCD"], 0)
            l += [ms(o), ms(v), dp(v - o)]
        lin.append(l)
        S.append(md(["Graphs from", "Network, all", "Network, nested", "Nested − all (p)",
                     "Logistic, all", "Logistic, nested", "Nested − all (p)"], lin))
        S.append("\n**(d) Classifiers that depend on the templates in other ways**\n")
        with open(ROOT / "runs" / "_microestados_aseeg" / "parametros.csv", encoding="utf-8") as fh:
            L = list(csv.DictReader(fh))
        tab = {(r["sujeito"], r["condicao"]): [float(r[q]) for q in PARAMS] for r in L}
        X = np.array([np.subtract(tab[(s_, "EO")], tab[(s_, "EC")]) for s_ in comuns])
        o12 = []
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(n), yv):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], yv[tr])
            o12.append(roc_auc_score(yv[te], clf.predict_proba(X[te])[:, 1]))
        o12 = np.array(o12); n12 = np.array([f["auc12"] for f in Fs])
        lin = [["Logistic regression on the change of the 12 microstate parameters", "Templates of all participants", ms(o12),
                "Nested templates", ms(n12), dp(n12 - o12)]]
        for mod, nome in (("gat", "Network"), ("logreg", "Logistic regression")):
            q = aucs(base, "REAT", "qualquer", mod); j = aucs(base, "REAT", "janela", mod)
            lin.append([f"{nome} on reactivity graphs", "\"Any state\" graphs (templates delimit segments)", ms(q),
                        "Contiguous windows (no templates)", ms(j), dp(j - q)])
        S.append(md(["Classifier", "Original input", "AUC", "Control input", "AUC", "Control − original (p)"], lin))
        sor = vz.with_name(vz.name + "_sorteio")
        if (sor / "fold_24.json").exists():
            P = [json.loads((sor / f"fold_{k:02d}.json").read_text(encoding="utf-8")) for k in range(25)]
            S.append("\n**(e) Separating the templates from the random draw of the graphs (logistic baseline, reactivity graphs by class)**\n")
            col, lin = {"o": [], "s": [], "n": []}, []
            for cl in "ABCD":
                o = aucs(base, "REAT", cl, "logreg")
                sr = np.array([f["auc"][cl]["logreg"] for f in P]); v = np.array([f["auc"][cl]["logreg"] for f in Fs])
                col["o"].append(o); col["s"].append(sr); col["n"].append(v)
                lin.append([f"Class {cl}", ms(o), ms(sr), ms(v), dp(sr - o), dp(v - sr)])
            o, sr, v = (np.mean(col[k], 0) for k in ("o", "s", "n"))
            lin.append(["Mean of the four classes", ms(o), ms(sr), ms(v), dp(sr - o), dp(v - sr)])
            S.append(md(["Graphs from", "Templates of all, original draw", "Templates of all, new draws", "Nested templates, new draws",
                         "New draws − original draw (p)", "Nested − all, same draws (p)"], lin))

    an = ROOT / "runs" / "_microestados_aninhado" / "resumo.json"
    if an.exists() and (vz / "fold_24.json").exists():
        Jn = json.loads(an.read_text(encoding="utf-8"))
        fm = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"
        fd = lambda v: num("%+.3f (%.3f)" % tuple(v))
        S.append("\n**(f) Classification with \"any state\" graphs: the four inputs of Table 3 under the two protocols**\n")
        nomes = {"EC": "Eyes closed only", "EO": "Eyes open only", "REAT": "Reactivity (EO minus EC)", "ECEO": "Both conditions concatenated"}
        S.append(md(["Input", "Network, all", "Network, nested", "Nested − all (p)", "Logistic, all", "Logistic, nested", "Nested − all (p)"],
                    [[nomes[c], fm(Jn["tabela3"][c]["gat_antes"]), fm(Jn["tabela3"][c]["gat"]), fd(Jn["tabela3"][c]["gat_dif"]),
                      fm(Jn["tabela3"][c]["log_antes"]), fm(Jn["tabela3"][c]["log"]), fd(Jn["tabela3"][c]["log_dif"])] for c in ("EC", "EO", "REAT", "ECEO")]))

    # ---- S10 e S11: tabelas que estavam no texto principal até 29/11 (Tabelas 1 e 6 da revisão 87) --------------
    S.append("\n## Table S10. Datasets of the supplementary analyses\n")
    S.append("Sample sizes are patients / controls. Age is mean ± SD in years. The ASEEG cohort of the article is included for comparison.\n")
    S.append(md(["Cohort", "Patients / controls", "Clinical sample", "Condition", "Recording", "Electrodes used", "Age, patients / controls"], [
        ["ASEEG, Tehran (Bagherzadeh et al., 2025)", "51 / 50 (47 / 50 with both conditions)", "Schizophrenia", "EC and EO, 5 min each",
         "19 channels, distributed preprocessed at 128 Hz", "19", "31.5 ± 13.1 / 29.4 ± 8.3"],
        ["Warsaw (Olejarczyk and Jernajczyk, 2017)", "14 / 14", "Schizophrenia, inpatients, at least 7 days without antipsychotics", "EC, 15 min",
         "19 channels, 250 Hz", "19", "not available per subject"],
        ["Budapest (Racz et al., 2025)", "38 / 39", "Schizophrenia, medicated", "EC, about 2 min", "64 channels, 1000 Hz", "19",
         "33.9 ± 10.6 / 32.7 ± 9.7"],
        ["Moscow (Borisov et al., 2005)", "45 / 39", "Adolescents with schizophrenia-spectrum symptoms", "EC, 1 min", "16 channels, 128 Hz", "16",
         "not available per subject"],
        ["Pittsburgh (Salisbury et al., 2021a, 2021b)", "78 / 60", "First-episode psychosis", "EO with fixation, 5 to 17 min",
         "60 channels and vertical EOG, 1000 Hz", "19", "22.8 ± 4.9 / 22.9 ± 4.8"],
        ["Button-tone task (Ford et al., 2014)", "49 / 32", "Schizophrenia", "Three task conditions", "64 channels, 3-s epochs", "23",
         "40.0 ± 13.5 / 38.4 ± 13.9"]]))
    S.append("\n## Table S11. Theta connectivity by evoked-potential microstate in the button-tone task\n")
    S.append("Theta wPLI by microstate (state window minus baseline, mean over electrode pairs): contrast between conditions, by group. "
             "Condition 1: press plus tone; condition 2: tone only; condition 3: press only. d is patients minus controls; q is the false "
             "discovery rate over the eight tests.\n")
    S.append(md(["Microstate (window in condition 1, ms)", "Contrast", "Controls", "Patients", "d", "p", "q"], [[num(c) for c in l] for l in [
        ["M1, motor preparation (-344 to -47)", "1 minus 2", "+0.031", "-0.016", "-0.74", "0.002", "0.014"],
        ["M1, motor preparation (-344 to -47)", "1 minus 3", "+0.021", "-0.007", "-0.39", "0.091", "0.250"],
        ["M4, press (-47 to 70; 281 to 406)", "1 minus 2", "+0.017", "+0.003", "-0.19", "0.400", "0.533"],
        ["M4, press (-47 to 70; 281 to 406)", "1 minus 3", "+0.028", "+0.005", "-0.30", "0.197", "0.395"],
        ["M2, N1 (70 to 125; -398 to -344)", "1 minus 2", "+0.019", "+0.002", "-0.23", "0.325", "0.520"],
        ["M2, N1 (70 to 125; -398 to -344)", "1 minus 3", "+0.035", "+0.024", "-0.14", "0.546", "0.545"],
        ["M5, P2 (125 to 281)", "1 minus 2", "+0.009", "-0.003", "-0.15", "0.520", "0.545"],
        ["M5, P2 (125 to 281)", "1 minus 3", "+0.044", "+0.010", "-0.39", "0.094", "0.250"]]]))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "supplementary_tables.md").write_text("\n".join(S) + "\n", encoding="utf-8")
    # texto das seções suplementares, quando existir (não faz parte do repositório)
    texto = ROOT / "scripts" / "suplementar_texto.md"
    if texto.exists():
        (OUT / "supplementary_text.md").write_text(texto.read_text(encoding="utf-8"), encoding="utf-8")
    print("\n".join(S))


if __name__ == "__main__":
    main()
