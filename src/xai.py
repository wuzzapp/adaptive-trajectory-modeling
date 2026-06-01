from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def run_shap_analysis(model_pipeline, X: pd.DataFrame, figure_dir: Path, top_n: int = 20) -> pd.DataFrame:
    try:
        import shap
    except Exception:
        return pd.DataFrame([{"feature": "SHAP_NOT_AVAILABLE", "importance": 0.0}])

    try:
        pre = model_pipeline.named_steps["pre"]
        clf = model_pipeline.named_steps["clf"]
        Xt = pre.transform(X)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        feature_names = pre.get_feature_names_out()
        if Xt.shape[0] > 2000:
            Xt_use = Xt[:2000]
        else:
            Xt_use = Xt

        if clf.__class__.__name__ in {"XGBClassifier", "LGBMClassifier", "RandomForestClassifier"}:
            explainer = shap.TreeExplainer(clf)
            sv_values = explainer.shap_values(Xt_use, check_additivity=False)
            if isinstance(sv_values, list):
                sv_values = sv_values[1] if len(sv_values) > 1 else sv_values[0]

            class _SV:
                pass

            sv = _SV()
            sv.values = sv_values
            vals = abs(sv.values).mean(axis=0)
        else:
            explainer = shap.Explainer(clf, Xt_use)
            sv = explainer(Xt_use)
            vals = abs(sv.values).mean(axis=0)

        vals = abs(sv.values).mean(axis=0)
        imp = pd.DataFrame({"feature": feature_names, "importance": vals}).sort_values("importance", ascending=False)

        shap.summary_plot(sv.values, Xt_use, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(figure_dir / "shap_summary.png", dpi=300)
        plt.savefig(figure_dir / "shap_summary.svg")
        plt.close()

        shap.summary_plot(sv.values, Xt_use, feature_names=feature_names, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(figure_dir / "shap_bar.png", dpi=300)
        plt.savefig(figure_dir / "shap_bar.svg")
        plt.close()

        for f in imp.head(min(3, len(imp)))["feature"].tolist():
            idx = list(feature_names).index(f)
            shap.dependence_plot(idx, sv.values, Xt_use, feature_names=feature_names, show=False)
            plt.tight_layout()
            safe_name = f.replace("/", "_").replace(" ", "_")
            plt.savefig(figure_dir / f"shap_dependence_{safe_name}.png", dpi=300)
            plt.close()

        return imp.head(top_n)
    except Exception as exc:
        return pd.DataFrame([{"feature": "SHAP_FAILED", "importance": 0.0, "note": str(exc)}])
