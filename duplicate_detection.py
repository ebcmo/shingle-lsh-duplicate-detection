"""
Scalable product duplicate detection with locality-sensitive hashing (LSH) on title shingles.

Code for the paper "Scalable Product Duplicate Detection with Filtered Shingles" (Text Mining and Recommender Systems,
Erasmus University Rotterdam). Each product title is cleaned and represented by its set of character
3-shingles; shingles that occur in more than a share max_df of the titles are removed before minhashing.
LSH then selects candidate pairs, which are classified with a sequence of rules and a weighted similarity.

Pipeline per product:
    clean title -> set of shingles -> remove frequent shingles -> minhash signature -> LSH candidate pairs
    -> classify each candidate pair (same-shop rule, feature conflict, model code, weighted similarity)

Evaluation: bootstraps (about 63% training, 37% test); the frequency filter and the parameters theta and mu
are fitted on the training data, and all measures are computed on the test data and averaged.
The modelID is only used to build the answer key for tuning and evaluation, never as input for the method.

Usage:
    python duplicate_detection.py                     (data in data/TVs-all-merged.json, output in results/)
    python duplicate_detection.py --data path/to/TVs-all-merged.json --output results

Output (in the output folder):
    fig_measures_grid.pdf/.png      Figure 1: PQ, PC, F1* and F1 against the fraction of comparisons
    table_fraction.tex              Table 1: filter levels at about 2% and 5% of comparisons
    table_full.tex                  Table 2 (appendix): all settings, with and without the same-shop rule
    results_per_bootstrap.csv       every single run
    results_mean_rule_True.csv      mean over the bootstraps per setting, with the same-shop rule
    results_mean_rule_False.csv     the same, without the same-shop rule
    summary.txt                     data statistics reported in the paper and the run time
"""

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw figures without opening a window
import matplotlib.pyplot as plt
import pandas as pd


# ===== Parameters =====
# All settings of the experiments are collected here, so that every result in the paper can be reproduced
# by changing only this block.

# Fixed
K = 3                 # shingle length; titles are short, so short shingles are used
P = 2_147_483_647     # large prime (2^31 - 1), much larger than the number of shingles (rows)
N_HASHES = 120        # signature length n; fixed, so it does not grow with the vocabulary, and has many divisors
SEED = 69             # one seed for the hash functions and the bootstraps, so every run gives the same results
GAMMA = 0.75          # minimum q-gram similarity for two keys to count as the same feature (as in MSM)
FEATURE_RULES = {"brand": "words", "size": "numbers", "resolution": "numbers"}  # key keyword -> compare words/numbers

# Varied (each value is a separate experiment)
N_BOOTSTRAPS = 5                   # minimum required by the assignment
R_VALUES = [2, 3, 4, 5, 6, 8]      # rows per band (divisors of N_HASHES); together they span the trade-off curves
MAX_DFS = [1.0, 0.5, 0.2, 0.1]     # remove shingles in more than this share of the training titles (1.0 = no filter)
SAME_SHOP_RULES = [True, False]    # True: products from the same shop are never duplicates; False: ablation

# Tuned on the training data of each bootstrap
THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]  # minimum similarity for a duplicate (theta)
MUS = [0.1, 0.25, 0.5, 0.75, 0.9]                                      # weight of the title similarity (mu)

# Default locations (can be changed on the command line)
DATA_PATH = Path("data") / "TVs-all-merged.json"
OUTPUT_DIR = Path("results")


# Setting for the failure analysis: one LSH setting in the first bootstrap, with the same-shop rule
FAILURE_MAX_DF = 0.2
FAILURE_R = 3


# ===== Load data =====

def read_json(path):
    """Read the dataset (a JSON file that maps each modelID to its shop listings)."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def to_products(data):
    """Flatten the dataset to one entry per shop listing (the grouping by modelID is not used as input)."""
    return [product for offers in data.values() for product in offers]


# ===== Similarity measures =====

def qgram_sim(s1, s2, q=3):
    """Q-gram similarity of two strings, as in MSM: padded q-grams, counted with repeats."""
    pad = "#" * (q - 1)  # padding gives the first and last characters as much weight as the others
    g1 = Counter((pad + s1 + pad)[i:i + q] for i in range(len(s1) + q - 1))
    g2 = Counter((pad + s2 + pad)[i:i + q] for i in range(len(s2) + q - 1))
    n1, n2 = sum(g1.values()), sum(g2.values())
    distance = sum(abs(g1[g] - g2[g]) for g in g1.keys() | g2.keys())
    return (n1 + n2 - distance) / (n1 + n2) if n1 + n2 else 0


@lru_cache(maxsize=None)
def qgram_sim_cached(s1, s2):
    """Cached q-gram similarity: many KVP values repeat across products, so this saves most of the scoring time."""
    return qgram_sim(s1, s2)


def cosine_sim(tokens1, tokens2):
    """Cosine similarity of two word lists (word-count vectors), as in TMWM."""
    v1, v2 = Counter(tokens1), Counter(tokens2)
    dot = sum(v1[t] * v2[t] for t in v1)
    norm1 = math.sqrt(sum(c * c for c in v1.values()))
    norm2 = math.sqrt(sum(c * c for c in v2.values()))
    return dot / (norm1 * norm2) if norm1 and norm2 else 0


# ===== Title cleaning =====

# Web addresses are recognised by their ending instead of a list of known shops, so new shops are handled too.
WEBSITE = re.compile(r"\b[a-z0-9-]+\.(com|net|org|nl|de|be|fr|eu|ca|co\.uk|uk)\b")

# Words that mix digits and letters but describe a unit, not a model (e.g. 1080p, 120hz, 55inch, 3d).
UNIT = re.compile(r"^\d+(\.\d+)?(inch|hz|p|k|d|w|cdm2|mm|lbs)?$")


def shop_pattern(shop):
    """Pattern for the listing's own shop name, derived from its shop field (e.g. "bestbuy.com" -> "best buy")."""
    name = shop.lower().split(".")[0]           # "bestbuy.com" -> "bestbuy"
    name = re.sub(r"[^a-z0-9]", "", name)
    letters = [re.escape(c) for c in name]
    return re.compile(r"\b" + r"[\s-]?".join(letters) + r"\b")  # optional space or hyphen between letters


def title_cleaning(title, shop):
    """Lowercase, remove shop names and web addresses, unify units and remove punctuation."""
    t = title.lower()
    t = WEBSITE.sub(" ", t)                                                      # any web address
    t = shop_pattern(shop).sub(" ", t)                                           # the listing's own shop name
    t = t.replace("\u201d", '"').replace("\u201c", '"')                           # curly quotes
    t = re.sub(r'(\d+(?:\.\d+)?)\s*(?:-?\s*inch(?:es)?|"|\')', r"\1inch ", t)   # 55", 55 inch -> 55inch
    t = re.sub(r"(\d+)\s*-?\s*(?:hz|hertz)\b", r"\1hz", t)                       # 120 Hz -> 120hz
    t = re.sub(r"\bdiagonal(?:ly)?\b|\bdiag\b\.?", "diag", t)
    t = re.sub(r"\s[-\u2013/]\s?|[-\u2013/]\s", " ", t)                               # separators next to a space
    t = re.sub(r"[-/]", "", t)                                                   # lc-60le650u -> lc60le650u
    t = re.sub(r"[()\[\],;]", " ", t)                                            # brackets and punctuation
    t = re.sub(r"(?<!\d)[.:]|[.:](?!\d)", " ", t)                                # dots/colons outside numbers
    return re.sub(r"\s+", " ", t).strip()


def model_code(title):
    """Model code in a cleaned title: the longest word of at least 5 characters with letters and digits,
    that is not a unit (units such as 55inch are shared by many different TVs)."""
    candidates = [w for w in title.split()
                  if len(w) >= 5
                  and re.search(r"[a-z]", w)
                  and re.search(r"\d", w)
                  and not UNIT.match(w)]
    return max(candidates, key=len) if candidates else None


# ===== Shingling and frequency filter =====

def shingle(text, k=K):
    """Set of all k-character shingles of a text, spaces included (a set, as Jaccard similarity ignores counts)."""
    return {text[i:i + k] for i in range(len(text) - k + 1)}


def build_vocabulary(shingle_sets):
    """Give each distinct shingle a row number (the rows of the characteristic matrix, which is never built)."""
    all_shingles = set().union(*shingle_sets)
    return {sh: row for row, sh in enumerate(sorted(all_shingles))}


def shingles_to_rows(shingles, vocabulary):
    """Shingle set -> set of row numbers (where the 1s are in the product's column)."""
    return {vocabulary[sh] for sh in shingles}


def frequent_shingles(shingle_sets, max_df):
    """Shingles that occur in more than a share max_df of the titles (the idea behind IDF weighting)."""
    doc_freq = Counter(sh for shingles in shingle_sets for sh in shingles)
    n = len(shingle_sets)
    return {sh for sh, count in doc_freq.items() if count / n > max_df}


def filter_shingles(shingles, frequent):
    """Remove the frequent shingles; keep the original set if nothing would be left (an empty set has no minhash)."""
    kept = shingles - frequent
    return kept if kept else shingles


# ===== Minhashing =====

def make_hash_functions(n, p=P, seed=SEED):
    """n random pairs (a, b); each defines h(x) = (a*x + b) mod p, which simulates a random row permutation."""
    rng = random.Random(seed)
    return [(rng.randint(1, p - 1), rng.randint(0, p - 1)) for _ in range(n)]  # a >= 1, otherwise h is constant


def minhash_signature(rows, hash_functions, p=P):
    """Per hash function, the smallest hash value over the product's rows."""
    return [min((a * r + b) % p for r in rows) for a, b in hash_functions]


# ===== LSH =====

def lsh_candidates(signatures, n_bands, rows_per_band):
    """Products with identical values in at least one band become candidate pairs.

    For each band, the band values are the key of a hash table (a dict), so products are never compared
    pairwise and only products with exactly the same band share a bucket.
    """
    candidates = set()  # a set, so a pair that shares several bands is still compared only once
    for band in range(n_bands):
        buckets = defaultdict(list)
        start, end = band * rows_per_band, (band + 1) * rows_per_band
        for product, sig in signatures.items():
            buckets[tuple(sig[start:end])].append(product)
        for products in buckets.values():
            if len(products) > 1:
                candidates.update(combinations(products, 2))
    return candidates


# ===== Key-value pairs (featuresMap) =====

def build_key_neighbors(feature_maps, gamma=GAMMA):
    """For every key name, all key names with q-gram similarity above gamma (as in MSM).
    Computed once for all distinct keys instead of for every candidate pair; it uses no labels."""
    keys = sorted({key for fm in feature_maps for key in fm})
    neighbors = {key: {key: 1.0} for key in keys}
    for k1, k2 in combinations(keys, 2):
        sim = qgram_sim(k1.lower(), k2.lower())
        if sim > gamma:
            neighbors[k1][k2] = sim
            neighbors[k2][k1] = sim
    return neighbors


def kvp_msm_sim(fm1, fm2, neighbors):
    """MSM-style KVP similarity: match each key to its most similar key in the other product, and average the
    q-gram similarity of the matched values, weighted by the key similarity. None if no keys match."""
    sim_sum, weight_sum = 0.0, 0.0
    for k1, v1 in fm1.items():
        best_key, best_sim = None, 0.0
        for k2, key_sim in neighbors[k1].items():
            if k2 in fm2 and key_sim > best_sim:
                best_key, best_sim = k2, key_sim
        if best_key is not None:
            value_sim = qgram_sim_cached(str(v1).lower(), str(fm2[best_key]).lower())
            sim_sum += best_sim * value_sim
            weight_sum += best_sim
    return sim_sum / weight_sum if weight_sum > 0 else None


def feature_values(features_map, keyword):
    """All values whose key name contains the keyword (shops name the same feature differently)."""
    return [str(v) for key, v in features_map.items() if keyword in key.lower()]


def value_tokens(text, kind):
    """Only the words (brand) or only the numbers (size, resolution), so different notations still match."""
    pattern = r"[a-z]+" if kind == "words" else r"\d+"
    return set(re.findall(pattern, text.lower()))


def compare_feature(fm1, fm2, keyword, kind):
    """True = match, False = conflict, None = unknown (a missing feature is no evidence against a duplicate)."""
    values1, values2 = feature_values(fm1, keyword), feature_values(fm2, keyword)
    if not values1 or not values2:
        return None
    t1 = set().union(*(value_tokens(v, kind) for v in values1))
    t2 = set().union(*(value_tokens(v, kind) for v in values2))
    if not t1 or not t2:
        return None
    return len(t1 & t2) > 0


def feature_conflict(fm1, fm2, rules=FEATURE_RULES):
    """True if brand, size or resolution clearly differs (no shared word or number)."""
    return any(compare_feature(fm1, fm2, keyword, kind) is False for keyword, kind in rules.items())


# ===== Duplicate detection =====

def pair_scores(candidates, df, neighbors):
    """Per candidate pair: (feature conflict, title cosine similarity, KVP similarity).
    This is the expensive part and does not depend on theta and mu, so it is computed once per candidate set."""
    titles, fms = df["title_words"], df["featuresMap"]
    return {(i, j): (feature_conflict(fms[i], fms[j]),
                     cosine_sim(titles[i], titles[j]),
                     kvp_msm_sim(fms[i], fms[j], neighbors))
            for i, j in candidates}


def predict_duplicates(scores, df, threshold, mu, same_shop_rule):
    """Classify the candidate pairs with four rules; the first rule that applies decides."""
    codes, shops = df["model_code"], df["shop"]
    predicted = set()
    for (i, j), (conflict, title_sim, kvp_sim) in scores.items():
        if same_shop_rule and shops[i] == shops[j]:              # rule 1: same shop -> not a duplicate
            continue
        if conflict:                                             # rule 2: clearly different feature
            continue
        a, b = codes[i], codes[j]
        if isinstance(a, str) and isinstance(b, str):            # rule 3: both titles have a model code
            if a.startswith(b) or b.startswith(a):               # prefix: shops add suffixes like "fxza"
                predicted.add((i, j))
            continue
        sim = title_sim if kvp_sim is None else mu * title_sim + (1 - mu) * kvp_sim  # rule 4
        if sim >= threshold:
            predicted.add((i, j))
    return predicted


# ===== Evaluation =====

def true_duplicate_pairs(model_ids):
    """All pairs of listings with the same modelID: the answer key (the only use of the modelID)."""
    groups = defaultdict(list)
    for product, model_id in model_ids.items():
        groups[model_id].append(product)
    return {pair for products in groups.values() for pair in combinations(products, 2)}


def evaluate_lsh(candidates, true_pairs):
    """Pair quality, pair completeness and F1* of the candidate pairs."""
    found = len(candidates & true_pairs)
    pq = found / len(candidates) if candidates else 0
    pc = found / len(true_pairs) if true_pairs else 0
    f1_star = 2 * pq * pc / (pq + pc) if pq + pc > 0 else 0
    return pq, pc, f1_star


def evaluate_final(predicted, true_pairs):
    """Precision, recall and F1 of the predicted duplicates. Recall counts all true duplicates,
    so duplicates that LSH missed also count as false negatives."""
    tp = len(predicted & true_pairs)
    fp = len(predicted - true_pairs)
    fn = len(true_pairs - predicted)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return precision, recall, f1


def bootstrap_split(n, rng):
    """Draw n listings with replacement: the unique drawn ones are the training set (about 63%),
    the ones never drawn the test set."""
    drawn = {rng.randrange(n) for _ in range(n)}
    train = sorted(drawn)
    test = [i for i in range(n) if i not in drawn]
    return train, test


def best_params(scores, df, true_pairs, same_shop_rule):
    """Grid search for theta and mu with the highest F1 on the training pairs."""
    best_t, best_mu, best_f1 = None, None, -1
    for t in THRESHOLDS:
        for mu in MUS:
            predicted = predict_duplicates(scores, df, t, mu, same_shop_rule)
            _, _, f1 = evaluate_final(predicted, true_pairs)
            if f1 > best_f1:
                best_t, best_mu, best_f1 = t, mu, f1
    return best_t, best_mu


# ===== Preparation =====

def prepare_data(path):
    """Load the listings and compute everything that does not depend on the bootstrap (done only once)."""
    products = to_products(read_json(path))
    df = pd.DataFrame({
        "shop": [p["shop"] for p in products],
        "title": [p["title"] for p in products],
        "modelID": [p["modelID"] for p in products],
        "featuresMap": [p["featuresMap"] for p in products],
    })
    df["title_clean"] = df.apply(lambda row: title_cleaning(row["title"], row["shop"]), axis=1)
    df["title_words"] = df["title_clean"].str.split()
    df["model_code"] = df["title_clean"].apply(model_code)
    df["shingles"] = df["title_clean"].apply(shingle)
    neighbors = build_key_neighbors(df["featuresMap"])
    vocabulary = build_vocabulary(df["shingles"])
    return df, neighbors, vocabulary


def make_signatures(df, train, vocabulary, hash_functions, max_df):
    """Minhash signatures after the frequency filter. Document frequencies are counted on the training titles
    only, and the filter is then applied to all titles, as it would be to new products."""
    frequent = frequent_shingles(list(df["shingles"].loc[train]), max_df)
    filtered = df["shingles"].apply(lambda sh: filter_shingles(sh, frequent))
    signatures = filtered.apply(lambda sh: minhash_signature(shingles_to_rows(sh, vocabulary), hash_functions))
    return signatures, len(frequent)


# ===== Output =====

def fmt(seconds):
    """Seconds -> "1h 02m 03s"."""
    seconds = int(seconds)
    h, m, s = seconds // 3600, seconds % 3600 // 60, seconds % 60
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def data_summary(df):
    """The data statistics reported in the paper."""
    true_pairs = true_duplicate_pairs(df["modelID"])
    same_shop = [pair for pair in true_pairs if df["shop"][pair[0]] == df["shop"][pair[1]]]
    doc_freq = Counter(sh for shingles in df["shingles"] for sh in shingles)
    top3_share = min(count for _, count in doc_freq.most_common(3)) / len(df)
    lines = [
        f"products: {len(df)}",
        f"products per shop: {df['shop'].value_counts().to_dict()}",
        f"distinct modelIDs (unique TVs): {df['modelID'].nunique()}",
        f"true duplicate pairs: {len(true_pairs)}, of which within the same shop: {len(same_shop)}",
        f"distinct shingles (k = {K}): {len(doc_freq)}, average per title: {df['shingles'].apply(len).mean():.1f}",
        f"the three most common shingles occur in at least {top3_share:.0%} of the titles",
    ]
    for max_df in MAX_DFS:
        if max_df < 1.0:
            frequent = {sh for sh, count in doc_freq.items() if count / len(df) > max_df}
            share = df["shingles"].apply(lambda s: len(s & frequent) / len(s) if s else 0).mean()
            lines.append(f"max_df = {max_df}: removes {len(frequent)} shingles, {share:.0%} of an average title")
    return lines


def mean_and_std(df_results, rule):
    """Mean and standard deviation over the bootstraps, per setting, for one value of the same-shop rule."""
    part = df_results[df_results["same_shop_rule"] == rule].drop(columns=["bootstrap", "same_shop_rule"])
    if part.empty:
        return None, None
    group = ["max_df", "r", "b"]
    return part.groupby(group).mean().reset_index(), part.groupby(group).std().reset_index()


def plot_measures(df_mean, path):
    """Figure 1: PQ, PC, F1* and F1 against the fraction of comparisons (log scale), one line per filter level.
    Made at its final size (12.2 cm, the LNCS text width), so the 8 pt text is not scaled in LaTeX."""
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
    markers = {1.0: "o", 0.5: "s", 0.2: "^", 0.1: "D"}  # different markers: readable in black and white
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.0), sharex=True)
    for ax, metric in zip(axes.flat, ["PQ", "PC", "F1*", "F1"]):
        for max_df in sorted(df_mean["max_df"].unique(), reverse=True):  # no filter first
            part = df_mean[df_mean["max_df"] == max_df].sort_values("fraction")
            label = "no filter" if max_df == 1.0 else f"max_df = {max_df}"
            ax.plot(part["fraction"], part[metric], marker=markers.get(max_df, "o"),
                    markersize=2.5, linewidth=1, label=label)
        ax.set_xscale("log")
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
        ax.tick_params(length=2, width=0.6, pad=1.5)
        ax.grid(alpha=0.3, linewidth=0.5)
        top_left = metric in ("PC", "F1")  # measure name in the panel corner without lines
        ax.text(0.03 if top_left else 0.97, 0.92, metric, transform=ax.transAxes, fontweight="bold",
                ha="left" if top_left else "right", va="top")
    for ax in axes[1]:
        ax.set_xlabel("fraction of comparisons", labelpad=1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8, h_pad=0.4)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def latex_table_fraction(mean_with, mean_without, targets=(0.02, 0.05)):
    """Table 1: the filter levels at about the same fractions of comparisons.

    The fraction cannot be set directly (it follows from r), so per filter level the r whose fraction is closest
    to each target is used. A setting that was already shown for an earlier target is left out and noted in the
    caption (that filter level has no setting near the target).
    """
    without = mean_without.set_index(["max_df", "r"]) if mean_without is not None else None
    used, rows, missing = set(), [], []
    for target in targets:
        rows.append("\\midrule")
        first = True
        for max_df in sorted(mean_with["max_df"].unique(), reverse=True):  # no filter first
            part = mean_with[mean_with["max_df"] == max_df]
            row = part.loc[(part["fraction"] - target).abs().idxmin()]
            key = (max_df, row["r"])
            if key in used:
                missing.append(f"$\\mathit{{max\\_df}} = {max_df}$ has no setting near {100 * target:.0f}\\%")
                continue
            used.add(key)
            label = f"$\\approx${100 * target:.0f}\\%" if first else ""
            name = "no filter" if max_df == 1.0 else f"{max_df}"
            f1_without = f"{without.loc[key, 'F1']:.2f}" if without is not None and key in without.index else "--"
            rows.append(f"{label} & {name} & {100 * row['fraction']:.1f} & {row['PQ']:.4f} & {row['PC']:.2f} & "
                        f"{row['F1']:.2f} & {f1_without} \\\\")
            first = False
    note = "; " + ", ".join(missing) + " (see Appendix~\\ref{app:full})" if missing else ""
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Results per filter level at about " + " and ".join(f"{100 * t:.0f}\\%" for t in targets)
        + f" of comparisons (mean over {N_BOOTSTRAPS} bootstraps){note}.}}",
        "\\label{tab:fraction}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        " & & & & & \\multicolumn{2}{c}{$F1$} \\\\",
        "\\cmidrule(lr){6-7}",
        "Target & $\\mathit{max\\_df}$ & Fraction (\\%) & PQ & PC & with rule & without rule \\\\",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def latex_table_full(mean_with, std_with, mean_without, std_without):
    """Table 2 (appendix): all settings and measures, with and without the same-shop rule.
    Fraction, PQ, PC and F1* do not depend on the rule (it only acts after LSH), so they are shown once."""
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        f"\\caption{{Results for all settings (mean over {N_BOOTSTRAPS} bootstraps): fraction of comparisons (\\%), "
        "PQ, PC, $F1^*$, "
        "and precision, recall and $F1$ with and without the same-shop rule, with the standard deviation over the "
        "bootstraps in brackets. Fraction, PQ, PC and $F1^*$ do not depend on the same-shop rule.}",
        "\\label{tab:all}",
        "\\footnotesize",  # smaller font, so that the twelve columns fit the LNCS text width
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llrccccccccc}",
        "\\toprule",
        " & & & & & & \\multicolumn{3}{c}{with same-shop rule} & \\multicolumn{3}{c}{without same-shop rule} \\\\",
        "\\cmidrule(lr){7-9} \\cmidrule(lr){10-12}",
        "$\\mathit{max\\_df}$ & $r$ & Frac. & PQ & PC & $F1^*$ & Prec. & Rec. & $F1$ & Prec. & Rec. & $F1$ \\\\",
        "\\midrule",
    ]
    with_ = mean_with.set_index(["max_df", "r"])
    sd_with = std_with.set_index(["max_df", "r"])
    without = mean_without.set_index(["max_df", "r"]) if mean_without is not None else None
    sd_without = std_without.set_index(["max_df", "r"]) if std_without is not None else None
    for i, max_df in enumerate(sorted(mean_with["max_df"].unique(), reverse=True)):  # no filter first
        if i > 0:
            lines.append("\\midrule")
        for j, r in enumerate(sorted(mean_with.loc[mean_with["max_df"] == max_df, "r"].unique())):
            key = (max_df, r)
            row = with_.loc[key]
            name = ("none" if max_df == 1.0 else f"{max_df}") if j == 0 else ""
            line = (f"{name} & {int(r)} & {100 * row['fraction']:.1f} & {row['PQ']:.4f} & {row['PC']:.2f} & "
                    f"{row['F1*']:.3f} & {row['precision']:.2f} & {row['recall']:.2f} & "
                    f"{row['F1']:.2f} ({sd_with.loc[key, 'F1']:.2f}) & ")
            if without is not None and key in without.index:
                w = without.loc[key]
                line += (f"{w['precision']:.2f} & {w['recall']:.2f} & "
                         f"{w['F1']:.2f} ({sd_without.loc[key, 'F1']:.2f}) \\\\")
            else:
                line += "-- & -- & -- \\\\"
            lines.append(line)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


# ===== Failure analysis =====

def deciding_rule(score, codes, shops, i, j, threshold, mu, same_shop_rule):
    """Same decision as predict_duplicates for one pair, but also return which rule decided."""
    conflict, title_sim, kvp_sim = score
    if same_shop_rule and shops[i] == shops[j]:
        return False, "rule 1: same shop"
    if conflict:
        return False, "rule 2: feature conflict"
    a, b = codes[i], codes[j]
    if isinstance(a, str) and isinstance(b, str):
        if a.startswith(b) or b.startswith(a):
            return True, "rule 3: model codes match"
        return False, "rule 3: model codes differ"
    sim = title_sim if kvp_sim is None else mu * title_sim + (1 - mu) * kvp_sim
    if sim >= threshold:
        return True, "rule 4: similarity above threshold"
    return False, "rule 4: similarity below threshold"


def similar_ids(id1, id2):
    """True if two modelIDs differ only in notation (case, hyphens, a suffix), e.g. LC-60LE750U and LC60LE750U.
    Such false positives are most likely the same TV, i.e. noise in the gold standard."""
    a, b = re.sub(r"[^a-z0-9]", "", str(id1).lower()), re.sub(r"[^a-z0-9]", "", str(id2).lower())
    return a.startswith(b) or b.startswith(a)


def failure_analysis(df, neighbors, vocabulary, max_df=FAILURE_MAX_DF, rows_per_band=FAILURE_R):
    """Classify the errors on the test set of the first bootstrap, for one LSH setting and with the same-shop rule.

    False positives are labelled by the rule that wrongly accepted them, false negatives by the step that lost them
    (LSH, or the rule that wrongly rejected them). Returns a table of all errors and a short count per reason.
    """
    rng = random.Random(SEED)                                    # same split as the first bootstrap of the experiment
    train, test = bootstrap_split(len(df), rng)
    hash_functions = make_hash_functions(N_HASHES)
    signatures, _ = make_signatures(df, train, vocabulary, hash_functions, max_df)
    n_bands = N_HASHES // rows_per_band
    train_candidates = lsh_candidates(signatures.loc[train], n_bands, rows_per_band)
    test_candidates = lsh_candidates(signatures.loc[test], n_bands, rows_per_band)
    train_true = true_duplicate_pairs(df["modelID"].loc[train])
    test_true = true_duplicate_pairs(df["modelID"].loc[test])
    threshold, mu = best_params(pair_scores(train_candidates, df, neighbors), df, train_true, True)

    scores = pair_scores(test_candidates | test_true, df, neighbors)  # also score missed duplicates, to explain them
    codes, shops = df["model_code"], df["shop"]
    rows = []
    for (i, j), score in scores.items():
        is_true = (i, j) in test_true
        if (i, j) not in test_candidates:
            if is_true:
                rows.append(("false negative", "not a candidate pair (LSH)", i, j))
            continue
        predicted, reason = deciding_rule(score, codes, shops, i, j, threshold, mu, True)
        if predicted and not is_true:
            rows.append(("false positive", reason, i, j))
        elif is_true and not predicted:
            rows.append(("false negative", reason, i, j))

    errors = pd.DataFrame([{
        "type": kind, "reason": reason,
        "modelIDs_differ_only_in_notation": similar_ids(df["modelID"][i], df["modelID"][j]) if kind == "false positive" else None,
        "shop_1": df["shop"][i], "shop_2": df["shop"][j],
        "modelID_1": df["modelID"][i], "modelID_2": df["modelID"][j],
        "model_code_1": codes[i], "model_code_2": codes[j],
        "title_1": df["title"][i], "title_2": df["title"][j],
    } for kind, reason, i, j in rows])

    lines = [f"failure analysis: first bootstrap, max_df = {max_df}, r = {rows_per_band}, same-shop rule, "
             f"tuned threshold = {threshold}, mu = {mu}",
             f"test duplicates: {len(test_true)}, candidate pairs: {len(test_candidates)}"]
    if len(errors):
        for (kind, reason), count in errors.groupby(["type", "reason"]).size().items():
            lines.append(f"  {kind:15s} {reason:40s} {count}")
        fp = errors[errors["type"] == "false positive"]
        if len(fp):
            lines.append(f"  false positives whose modelIDs differ only in notation: "
                         f"{int(fp['modelIDs_differ_only_in_notation'].sum())} of {len(fp)}")
    return errors, lines


# ===== Experiment =====

def run_experiments(df, neighbors, vocabulary):
    """Run all settings in all bootstraps and return one row of results per run.

    The loops go from expensive to cheap: signatures per (bootstrap, max_df), candidates and scores per r,
    and only the cheap tuning and classification per value of the same-shop rule.
    """
    hash_functions = make_hash_functions(N_HASHES)  # the same in every bootstrap: only the data split differs
    rng = random.Random(SEED)
    n_steps = N_BOOTSTRAPS * len(MAX_DFS) * len(R_VALUES)
    steps_done, start = 0, time.perf_counter()
    results = []

    for boot in range(N_BOOTSTRAPS):
        train, test = bootstrap_split(len(df), rng)
        train_true_pairs = true_duplicate_pairs(df["modelID"].loc[train])
        test_true_pairs = true_duplicate_pairs(df["modelID"].loc[test])
        test_total_pairs = len(test) * (len(test) - 1) // 2

        for max_df in MAX_DFS:
            t0 = time.perf_counter()
            signatures, n_removed = make_signatures(df, train, vocabulary, hash_functions, max_df)
            signature_time = time.perf_counter() - t0

            for rows_per_band in R_VALUES:
                n_bands = N_HASHES // rows_per_band
                # LSH separately on training and test products, so no candidate pair mixes the two sets
                train_candidates = lsh_candidates(signatures.loc[train], n_bands, rows_per_band)
                t0 = time.perf_counter()
                test_candidates = lsh_candidates(signatures.loc[test], n_bands, rows_per_band)
                lsh_time = time.perf_counter() - t0
                pq, pc, f1_star = evaluate_lsh(test_candidates, test_true_pairs)

                train_scores = pair_scores(train_candidates, df, neighbors)
                t0 = time.perf_counter()
                test_scores = pair_scores(test_candidates, df, neighbors)
                score_time = time.perf_counter() - t0

                for same_shop_rule in SAME_SHOP_RULES:
                    t, mu = best_params(train_scores, df, train_true_pairs, same_shop_rule)  # tuned on training
                    t0 = time.perf_counter()
                    predicted = predict_duplicates(test_scores, df, t, mu, same_shop_rule)   # applied to test
                    decision_time = score_time + time.perf_counter() - t0
                    precision, recall, f1 = evaluate_final(predicted, test_true_pairs)
                    results.append({
                        "bootstrap": boot, "same_shop_rule": same_shop_rule, "max_df": max_df,
                        "removed_shingles": n_removed, "r": rows_per_band, "b": n_bands,
                        "test_products": len(test), "test_duplicates": len(test_true_pairs),
                        "candidates": len(test_candidates), "fraction": len(test_candidates) / test_total_pairs,
                        "PQ": pq, "PC": pc, "F1*": f1_star, "threshold": t, "mu": mu,
                        "precision": precision, "recall": recall, "F1": f1,
                        "signature_time": signature_time, "lsh_time": lsh_time, "decision_time": decision_time,
                    })

                steps_done += 1
                elapsed = time.perf_counter() - start
                remaining = elapsed / steps_done * (n_steps - steps_done)  # rough estimate
                print(f"[{steps_done:3d}/{n_steps}] bootstrap {boot + 1}, max_df = {max_df}, r = {rows_per_band}"
                      f" | elapsed {fmt(elapsed)} | about {fmt(remaining)} left", flush=True)

    return pd.DataFrame(results)


def write_outputs(df_results, summary, failure_lines, output_dir, total_time):
    """Write the figure, the two LaTeX tables, the csv files and the summary."""
    df_results.to_csv(output_dir / "results_per_bootstrap.csv", index=False)
    mean_with, std_with = mean_and_std(df_results, True)
    mean_without, std_without = mean_and_std(df_results, False)
    if mean_with is None:
        raise SystemExit("The figure and the tables need SAME_SHOP_RULES to include True.")
    mean_with.to_csv(output_dir / "results_mean_rule_True.csv", index=False)
    if mean_without is not None:
        mean_without.to_csv(output_dir / "results_mean_rule_False.csv", index=False)

    plot_measures(mean_with, output_dir / "fig_measures_grid")
    (output_dir / "table_fraction.tex").write_text(latex_table_fraction(mean_with, mean_without))
    (output_dir / "table_full.tex").write_text(latex_table_full(mean_with, std_with, mean_without, std_without))

    report = ["===== data =====", *summary, "", "===== failure analysis =====", *failure_lines, "",
              f"total run time: {fmt(total_time)} ({N_BOOTSTRAPS} bootstraps)"]
    (output_dir / "summary.txt").write_text("\n".join(report))


def main():
    parser = argparse.ArgumentParser(description="Duplicate detection with LSH on filtered title shingles.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="path to TVs-all-merged.json")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="folder for the figure, tables and csv files")
    parser.add_argument("--failure-only", action="store_true",
                        help="only run the failure analysis (a few minutes instead of the full experiment)")
    args = parser.parse_args()

    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Loading and preparing {args.data} ...", flush=True)
    df, neighbors, vocabulary = prepare_data(args.data)
    summary = data_summary(df)
    print("\n".join(summary), "\n", flush=True)

    print(f"Failure analysis (first bootstrap, max_df = {FAILURE_MAX_DF}, r = {FAILURE_R}) ...", flush=True)
    errors, failure_lines = failure_analysis(df, neighbors, vocabulary)
    errors.to_csv(args.output / "failure_analysis.csv", index=False)
    print("\n".join(failure_lines), "\n", flush=True)
    if args.failure_only:
        print(f"Done in {fmt(time.perf_counter() - start)}. Errors written to: "
              f"{(args.output / 'failure_analysis.csv').resolve()}")
        return

    print(f"Running {N_BOOTSTRAPS} bootstraps x {len(MAX_DFS)} filter levels x {len(R_VALUES)} values of r ...",
          flush=True)
    df_results = run_experiments(df, neighbors, vocabulary)

    write_outputs(df_results, summary, failure_lines, args.output, time.perf_counter() - start)
    print(f"\nDone in {fmt(time.perf_counter() - start)}. Figure, tables and csv files written to: "
          f"{args.output.resolve()}")


if __name__ == "__main__":
    main()
