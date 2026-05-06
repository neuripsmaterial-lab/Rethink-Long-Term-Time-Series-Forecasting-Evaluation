
from __future__ import annotations
from common import *

def main():
    real = load_real()
    export_table(build_table1(real), "table1_benchmark_winner_summary")
    near_aug = augment_near_ties(load_near_ties(), real)
    export_table(build_table2(near_aug), "table2_near_tie_resolution_summary")
    export_table(build_table3(load_norm()), "table3_normalization_sensitivity_summary")
    export_table(build_table4(load_loss_best()), "table4_loss_audit_summary")
    export_table(build_table5(load_modern()), "table5_modern_sanity_slice")
    # also export winner map and rank matrix for convenience
    export_table(get_winner_summary(real), "aux_winner_map")
    export_table(rank_stats(real), "aux_rank_stats")
    export_table(near_aug, "aux_near_ties_augmented")

if __name__ == "__main__":
    main()
