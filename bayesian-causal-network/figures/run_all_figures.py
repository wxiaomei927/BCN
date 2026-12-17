"""Render all Chapter 5 figures (Fig. 2 - Fig. 7) into figures/rendered/."""

from plot_style import save_figure
import fig2_causcale_per_graph
import fig3_intervention_ate
import fig4_hyperparam_sensitivity
import fig5_ablation_errors
import fig6_runtime_comparison
import fig7_stage_time_breakdown


def main() -> None:
    specs = [
        ("fig2_causcale_per_graph", fig2_causcale_per_graph.build_figure),
        ("fig3_intervention_ate", fig3_intervention_ate.build_figure),
        ("fig4_hyperparam_sensitivity", fig4_hyperparam_sensitivity.build_figure),
        ("fig5_ablation_errors", fig5_ablation_errors.build_figure),
        ("fig6_runtime_comparison", fig6_runtime_comparison.build_figure),
        ("fig7_stage_time_breakdown", fig7_stage_time_breakdown.build_figure),
    ]
    for stem, builder in specs:
        outs = save_figure(builder(), stem)
        print(f"[OK] {stem}: {', '.join(p.name for p in outs)}")


if __name__ == "__main__":
    main()
