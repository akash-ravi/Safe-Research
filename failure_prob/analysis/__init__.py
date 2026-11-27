"""W3 analyses of the depth sweep (seen_val and LOTO only; unseen_test is never read). See docs/analyses.md.

    common   score-file discovery, layer labels, the matplotlib import check
    heatmap  layer x task ROC-AUC heatmap from a per_task.csv (depth sweep, or LOTO later)
    early    early detection: episode score = max step score over the first fraction of the B4 horizon
    task4    per-task episode / horizon / score-distribution diagnosis (seen data only)
    cka      linear CKA between layers on sampled train + seen_val steps
"""
