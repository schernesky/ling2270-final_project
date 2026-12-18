"""
LING 2270 Final Project - Spectral analysis of operation vectors

Inputs:
    period_opvecs.npy 18 x 29 x 1536 (Note - in alphabetical order)

Outputs:
    fig_fiedler.png
    fig_cut_by_layer.png
    move_cosines.csv
    removal_cosines.csv

Run:
    python3 spectral_analysis.py
"""

import csv
import itertools

import matplotlib.pyplot as plt
import numpy as np

# --- Global variables --- #
LAYER = 16
AXES = ["DN", "SV", "OAM", "ONP"]

# Ops in op_id order (see `ling2270-final_project-raw_data`)
    # NOTE: Even op_id = forward move (+)
    # odd op_id = backward (-)
OPS = ["dn:dual->nondual", "dn:nondual->dual",
       "sv:exist->percept", "sv:percept->exist",
       "sv:percept->obs", "sv:obs->percept",
       "oam:objective->apparent", "oam:apparent->objective",
       "oam:apparent->manifest", "oam:manifest->apparent",
       "onp:symbolic->meta", "onp:meta->symbolic",
       "onp:symbolic->qualified", "onp:qualified->symbolic",
       "onp:meta->qualified_meta", "onp:qualified_meta->meta",
       "onp:qualified->qualified_meta", "onp:qualified_meta->qualified"]
SIGN = np.array([+1, -1] * 9) # gets sign of direction for each in OPS
AXIS = np.array([op.split(":")[0].upper() for op in OPS]) # gets axis for each in OPS

STEPS = OPS[0::2] # even op_ids = 9 forward moves
MOVE_AXIS = AXIS[0::2] # the axes of the respective steps


# ------------ Helper functions ------------
def normal(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)

# gets all pair cosines for a matrix of values and returns the mean
def mean_pair_cosine(R):
    pairs = itertools.combinations(range(len(R)), 2)
    return np.mean([R[i] @ R[j] for i, j in pairs])

# Removal vector for each axis
def removal_vectors(V, s):
    removals = []
    for a in AXES:
        # Removal vector: what is "removed" in a removal (forward) operation,
        # relative to the shared information between add/remove
        removal = V[(AXIS == a) & (s == 1)].mean(0) - V[(AXIS == a) & (s == -1)].mean(0)
            # = (mean forward vector) - (mean backward vector)
        removals.append(removal)
    return normal(np.stack(removals))


# Fiedler vector of the graph of V
# Methodology taken from:
    # von Luxburg (2007), "A Tutorial on Spectral Clustering", sections 2-5
# Documentation:
    # numpy eigh: https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html
def fiedler(V):
    U = normal(V)
    D = 1 - U @ U.T # D = cosine distances

    off_diagonal = ~np.eye(len(V), dtype=bool) # check whether it is to itself
    sigma = np.mean(D[off_diagonal]) # bandwidth = mean
    W = np.exp(-D**2 / (2 * sigma**2)) # Gaussian kernel = affinity
    
    np.fill_diagonal(W, 0)
    L = np.diag(W.sum(1)) - W # graph Laplacian

    return np.linalg.eigh(L)[1][:, 1]  # 2nd eigenvector


# proportion of operations that are correctly assigned by an eigenvector
# i.e. the separability of forward and backward passes by the eigenvector
def cut_agreement(eig):
    match = np.mean(np.sign(eig) == SIGN)
    return max(match, 1 - match)


# cosine similarity between each of the 9 moves
def move_cosines(V):
    R = normal(V[0::2] - V[1::2]) # removals
    return R @ R.T # 9x9 matrix


# ------------ Main ------------
def main():
    opvecs = np.load("out/period_opvecs.npy")   # 18 ops x 29 layers x 1536 dims
    opvecs = opvecs[[sorted(OPS).index(op) for op in OPS]] # sort by op id
    V = opvecs[:, LAYER] # layer 16

    rng = np.random.default_rng(0)

    # 1. Shared removal direction
    # get actual scores
    R = removal_vectors(V, SIGN)
    obs = mean_pair_cosine(R)

    # get random assignments
    flips = itertools.product([1, -1], repeat=9) # all 512 ways to flip the 9 pairs
    null = np.array([mean_pair_cosine(removal_vectors(V, SIGN * np.repeat(flip, 2))) for flip in flips])

    performance = np.sum(null < obs)
    print(f"1. Mean cross-axis removal cosine, layer {LAYER}: {obs:.3f}")
    print(f"Performance: {performance} / {len(null)}\n")

    # write csv file
    with open("removal_cosines.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["axis_1", "axis_2", "cosine"])
        for i, j in itertools.combinations(range(4), 2):
            c = float(R[i] @ R[j])
            writer.writerow([AXES[i], AXES[j], c])

    # 2. Eigendecomposition
    eig = fiedler(V)
    layers = np.arange(1, opvecs.shape[1]) # start at 1
    # does fiedler vector agree with opvector's direction?
    agree = [cut_agreement(fiedler(opvecs[:, l])) for l in layers]
    print(f"2. Fiedler cut matches direction for {cut_agreement(eig)} of ops at layer {LAYER}")
    print("Layer by layer: " + " ".join(f"{l}:{a}" for l, a in zip(layers, agree)))

    # 3. Individual moves
    C = move_cosines(V)
    pairs = list(itertools.combinations(range(9), 2)) # 36 combinations of moves
    pair_cosines = [C[i, j] for i, j in pairs] # cosine scores
    rows = sorted(zip(pair_cosines, pairs), reverse=True)
    # save as data table for results
    with open("move_cosines.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["move_1", "move_2", "same_axis", "cosine"])
        for c, (i, j) in rows:
            writer.writerow([STEPS[i], STEPS[j], MOVE_AXIS[i] == MOVE_AXIS[j], c])

    # --- Figures ---
    # matplotlib docs: https://matplotlib.org/stable/api/pyplot_summary.html

    # 1. Fiedler values for operations
    order = np.argsort(eig)
    colors = ["blue" if SIGN[k] > 0 else "orange" for k in order] # colored by sign (remove /add)
    plt.figure(figsize=(7, 6)) # init
    plt.barh([OPS[k] for k in order], eig[order], color=colors)
    plt.axvline(0, color="gray")
    plt.tight_layout()
    plt.savefig("fig_fiedler.png", dpi=200) # write
    plt.close() # clear

    # 2. cut agreement per layer (syntax vs. sublation distinction)
    plt.figure(figsize=(6, 4)) # init
    plt.plot(layers, agree, marker="o")
    plt.axhline(0.5, color="gray", ls="--")
    plt.xlabel("Layer")
    plt.tight_layout()
    plt.savefig("fig_cut_by_layer.png", dpi=200) # write
    plt.close() # clear



if __name__ == "__main__":
    main()
