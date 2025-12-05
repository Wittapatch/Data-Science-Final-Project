import streamlit as st
import pandas as pd
import numpy as np
import ast

from math import inf
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score, classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBClassifier
import plotly.express as px
import plotly.figure_factory as ff

DATA_EXPORT = Path("exports/research_papers_full_with_metrics.csv")
DEFAULT_RANDOM_STATE = 42

np.random.seed(DEFAULT_RANDOM_STATE)


def configure_page():
    """Set the Streamlit title/layout so every rerun feels consistent."""
    st.set_page_config(
        page_title="Scopus Citation Classifier",
        layout="wide",
    )


@st.cache_data(show_spinner="Loading Scopus data …")
def load_data(csv_path: Path = DATA_EXPORT):
    """Pull the exported CSV once and cache it between reruns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected data export at {csv_path} but it was not found")
    return pd.read_csv(csv_path)


def parse_keywords(x):
    """Normalize keyword blobs into a simple Python list."""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    return ast.literal_eval(x)


def format_classification_report(report_dict: dict) -> pd.DataFrame:
    """Repackage sklearn's dict into a tidy dataframe that is nicer to read."""
    report_df = pd.DataFrame(report_dict).T
    if "f1-score" in report_df.columns:
        report_df.rename(columns={"f1-score": "f1_score"}, inplace=True)
    columns_to_show = [col for col in ["precision", "recall", "f1_score", "support"] if col in report_df.columns]
    formatted = report_df[columns_to_show].copy()
    for metric_col in ["precision", "recall", "f1_score"]:
        if metric_col in formatted.columns:
            formatted[metric_col] = formatted[metric_col].apply(lambda x: round(x, 3) if pd.notna(x) else x)
    if "support" in formatted.columns:
        formatted["support"] = formatted["support"].apply(lambda x: int(x) if pd.notna(x) else x)
    return formatted


@st.cache_resource(show_spinner="Training model with current parameters ...")
def run_full_pipeline(
    df: pd.DataFrame,
    tf_max_features: int,
    ngram_max: int,
    k_min: int,
    k_max: int,
    k_step: int,
    depth_opts,
    nest_opts,
    lr_opts,
    cv_folds: int,
):
    if not depth_opts:
        depth_opts = [3, 5]
    if not nest_opts:
        nest_opts = [200]
    if not lr_opts:
        lr_opts = [0.1]

    df_clean = df.drop(columns=["file_id", "document_classification_codes"], errors="ignore")

    if "publication_date" in df_clean.columns:
        df_clean["publication_date"] = pd.to_datetime(
            df_clean["publication_date"],
            format="%d/%m/%Y",
            errors="coerce",
        )
        latest_date = df_clean["publication_date"].max()
        df_clean["days_from_latest_date"] = (latest_date - df_clean["publication_date"]).dt.days
        df_clean.drop(columns=["publication_date"], inplace=True)

    legacy_author_col = "authors" + "_count"
    if legacy_author_col in df_clean.columns:
        df_clean.drop(columns=[legacy_author_col], inplace=True)

    df_clean["refcount"] = pd.to_numeric(df_clean["refcount"], errors="coerce").astype("Int64")

    df_clean["citedbycount"] = df_clean["citedbycount"].astype("Int64")
    df_clean = df_clean[pd.notna(df_clean["citedbycount"])]

    y = (df_clean["citedbycount"] > df_clean["citedbycount"].quantile(0.8)).astype(int)

    df_clean["abstracts"] = df_clean["abstracts"].apply(lambda x: "" if pd.isna(x) else x)
    df_clean["comb_keywords"] = df_clean["keywords"].apply(
        lambda x: " ".join(parse_keywords(x))
    )
    df_clean["combined_text"] = (
        df_clean["citation_title"].fillna("")
        + " "
        + df_clean["sourcetitle"].fillna("")
        + " "
        + df_clean["comb_keywords"]
        + " "
        + df_clean["abstracts"]
    )

    tfidf = TfidfVectorizer(
        max_features=tf_max_features,
        stop_words="english",
        ngram_range=(1, ngram_max),
        min_df=2,
        max_df=0.85,
        sublinear_tf=True,
    )
    text_matrix = tfidf.fit_transform(df_clean["combined_text"])
    text_shape = text_matrix.shape

    text_matrix_normalized = normalize(text_matrix, norm='l2')
    
    n_components = min(100, text_matrix_normalized.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=DEFAULT_RANDOM_STATE)
    text_matrix_reduced = svd.fit_transform(text_matrix_normalized)
    
    text_matrix_scaled = normalize(text_matrix_reduced, norm='l2')

    best_score = -inf
    best_k = None
    best_model = None
    sil_scores = {}
    k_values = list(range(k_min, k_max + 1, k_step))

    for k in k_values:
        km = KMeans(k, random_state=DEFAULT_RANDOM_STATE, n_init=10)
        lab = km.fit_predict(text_matrix_scaled)
        score = silhouette_score(text_matrix_scaled, lab)
        sil_scores[k] = score
        if score > best_score:
            best_score = score
            best_k = k
            best_model = km

    if best_model is None:
        df_clean["topic_cluster"] = -1
    else:
        df_clean["topic_cluster"] = best_model.predict(text_matrix_scaled)

    drop_text_cols = [
        "citation_title",
        "sourcetitle",
        "keywords",
        "comb_keywords",
        "combined_text",
        "allauthors_name",
        "categories",
        "creator",
        "publishername",
        "creator_degree",
        "abstracts",
    ]
    X = df_clean.drop(columns=drop_text_cols, errors="ignore")
    X = X.drop(columns=["citedbycount"], errors="ignore")
    X = X.select_dtypes(include=[np.number])

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=DEFAULT_RANDOM_STATE,
        stratify=y,
    )

    param_grid = {
        "max_depth": depth_opts,
        "n_estimators": nest_opts,
        "learning_rate": lr_opts,
    }

    xgb_base = XGBClassifier(
        random_state=DEFAULT_RANDOM_STATE,
        use_label_encoder=False,
        eval_metric="logloss",
    )

    grid = GridSearchCV(
        xgb_base,
        param_grid=param_grid,
        n_jobs=-1,
        cv=cv_folds,
        verbose=1,
    )
    grid.fit(X_train, y_train)
    best_xgb = grid.best_estimator_
    best_xgb_params = grid.best_params_
    best_xgb_cv_score = grid.best_score_

    y_pred = best_xgb.predict(X_test)
    report_dict = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred)

    fi = best_xgb.feature_importances_
    fi_df = pd.DataFrame(
        {"feature": feature_names, "importance": fi}
    ).sort_values("importance", ascending=False)

    return {
        "df_clean": df_clean,
        "y": y,
        "text_shape": text_shape,
        "text_matrix": text_matrix,
        "sil_scores": sil_scores,
        "best_k": best_k,
        "best_sil": best_score,
        "best_model": best_model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "report_dict": report_dict,
        "cm": cm,
        "feature_importance": fi_df,
        "best_xgb": best_xgb,
        "X_all": X,
        "tfidf_params": {
            "max_features": tf_max_features,
            "ngram_max": ngram_max,
        },
        "xgb_param_grid": param_grid,
        "xgb_best_params": best_xgb_params,
        "xgb_best_cv_score": best_xgb_cv_score,
        "k_values": k_values,
        "cv_folds": cv_folds,
    }


def build_topic_impact_pipeline(
    data: pd.DataFrame,
    n_topics: int,
    max_docs: int,
    max_features: int = 3000,
):
    """Sample papers, learn topic clusters, and train a quick impact model."""
    required_cols = {"abstracts", "citedbycount"}
    if not required_cols.issubset(data.columns):
        return None

    work = data.copy()
    work["citedby_num"] = pd.to_numeric(work["citedbycount"], errors="coerce")
    if "refcount" in work.columns:
        work["refcount_num"] = pd.to_numeric(work["refcount"], errors="coerce")
    else:
        work["refcount_num"] = np.nan

    def keywords_to_text(val):
        if isinstance(val, list):
            return " ".join(str(v) for v in val if v)
        return ""

    kw_source = work.get("_keywords_list")
    kw_text = (
        kw_source.apply(keywords_to_text)
        if isinstance(kw_source, pd.Series)
        else pd.Series("", index=work.index)
    )

    title_series = (
        work["citation_title"].fillna("").astype(str)
        if "citation_title" in work.columns
        else pd.Series("", index=work.index)
    )
    abstract_series = (
        work["abstracts"].fillna("").astype(str)
        if "abstracts" in work.columns
        else pd.Series("", index=work.index)
    )

    text_series = (
        title_series + " " + abstract_series + " " + kw_text.reindex(work.index).fillna("")
    ).str.replace(r"\s+", " ", regex=True)

    work = work[(text_series.str.strip() != "") & work["citedby_num"].notna()].copy()
    work["combined_text"] = text_series[text_series.index.isin(work.index)]

    if len(work) < max(n_topics * 5, 200):
        return None

    sample = work.sample(min(max_docs, len(work)), random_state=DEFAULT_RANDOM_STATE)
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=2,
        max_df=0.85,
        sublinear_tf=True,
    )
    X_sample = vectorizer.fit_transform(sample["combined_text"])

    X_sample_normalized = normalize(X_sample, norm='l2')
    
    n_components = min(50, X_sample_normalized.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=DEFAULT_RANDOM_STATE)
    X_sample_reduced = svd.fit_transform(X_sample_normalized)
    X_sample_scaled = normalize(X_sample_reduced, norm='l2')

    kmeans = KMeans(n_clusters=n_topics, n_init=10, random_state=DEFAULT_RANDOM_STATE)
    kmeans.fit(X_sample_scaled)

    X_all = vectorizer.transform(work["combined_text"])
    X_all_normalized = normalize(X_all, norm='l2')
    X_all_reduced = svd.transform(X_all_normalized)
    X_all_scaled = normalize(X_all_reduced, norm='l2')
    work["topic_cluster"] = kmeans.predict(X_all_scaled)

    base_cols = ["allauthors_count", "refcount_num", "funding_count", "year"]
    for col in base_cols:
        if col not in work.columns:
            work[col] = 0
    work["allauthors_count"] = pd.to_numeric(work["allauthors_count"], errors="coerce").fillna(0)
    feature_df = work[base_cols].fillna(0)
    cluster_dummies = pd.get_dummies(
        work["topic_cluster"].astype(str), prefix="cluster"
    )
    X_train = pd.concat(
        [feature_df.reset_index(drop=True), cluster_dummies.reset_index(drop=True)],
        axis=1,
    )

    threshold = work["citedby_num"].quantile(0.75)
    y = (work["citedby_num"] >= threshold).astype(int)

    clf = XGBClassifier(
        max_depth=4,
        n_estimators=400,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=DEFAULT_RANDOM_STATE,
        objective="binary:logistic",
    )
    clf.fit(X_train, y)

    importance = (
        pd.DataFrame({"feature": X_train.columns, "importance": clf.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance["type"] = np.where(
        importance["feature"].str.startswith("cluster_"),
        "Topic cluster",
        "Other feature",
    )

    cluster_stats = (
        work.groupby("topic_cluster")
        .agg(
            avg_citations=("citedby_num", "mean"),
            papers=("topic_cluster", "size"),
        )
        .reset_index()
        .sort_values("avg_citations", ascending=False)
    )

    return {
        "model": clf,
        "vectorizer": vectorizer,
        "kmeans": kmeans,
        "cluster_stats": cluster_stats,
        "feature_importance": importance,
        "threshold": threshold,
    }
def run_models_page():
    """Render the Streamlit UI that wires all of the knobs together."""
    df = load_data()
    df["_keywords_list"] = df["keywords"].apply(parse_keywords)

    st.title("Scopus High-Impact Citation Classifier")
    st.caption("TF-IDF  →  KMeans topics  →  XGBoost (Top-20% cited label)")

    st.sidebar.header("Training parameters")

    tf_max_features = st.sidebar.slider(
        "TF-IDF max_features",
        min_value=1000,
        max_value=20000,
        value=5000,
        step=1000,
    )
    ngram_max = st.sidebar.selectbox(
        "TF-IDF max n-gram",
        options=[1, 2, 3],
        index=2,
    )

    k_min, k_max = st.sidebar.slider(
        "KMeans k range",
        min_value=2,
        max_value=40,
        value=(10, 20),
    )
    k_step = st.sidebar.selectbox(
        "KMeans k step",
        options=[1, 2, 3, 4, 5],
        index=2,
    )

    depth_opts = st.sidebar.multiselect(
        "XGB max_depth candidates",
        options=[3, 4, 5, 6, 7, 8, 9],
        default=[3, 5, 7, 9],
    )
    nest_opts = st.sidebar.multiselect(
        "XGB n_estimators candidates",
        options=[100, 200, 400, 800, 1200],
        default=[200, 400, 800],
    )
    lr_opts = st.sidebar.multiselect(
        "XGB learning_rate candidates",
        options=[0.01, 0.05, 0.1, 0.2],
        default=[0.01, 0.05, 0.1],
    )

    cv_folds = st.sidebar.slider(
        "Cross-validation folds (cv)",
        min_value=3,
        max_value=10,
        value=5,
    )

    st.sidebar.markdown("---")
    run_btn = st.sidebar.button("Train")

    st.markdown("---")
    st.subheader("1. Data loading")
    st.write("Current dataframe shape:", df.shape)

    if not run_btn:
        st.info("Set parameters in the sidebar, then click **Run training / re-train**.")
        st.stop()

    results = run_full_pipeline(
        df,
        tf_max_features,
        ngram_max,
        k_min,
        k_max,
        k_step,
        depth_opts,
        nest_opts,
        lr_opts,
        cv_folds,
    )

    st.success("Training finished with current parameters.")

    st.markdown("### 2. Current configuration")
    st.write("**TF-IDF**:", results["tfidf_params"])
    st.write("**KMeans k candidates**:", results["k_values"])
    st.write(
        "**Best k**:",
        results["best_k"],
        "with silhouette ≈",
        round(results["best_sil"], 3),
    )
    st.write("**XGBoost param grid**:", results["xgb_param_grid"])
    st.write("**XGBoost best parameters**:", results["xgb_best_params"])
    st.write("**XGBoost best CV score**:", f"{results['xgb_best_cv_score']:.4f}")
    st.write("**CV folds**:", results["cv_folds"])

    sil_df = pd.DataFrame(
        {"k_clusters": list(results["sil_scores"].keys()),
         "silhouette": list(results["sil_scores"].values())}
    )
    fig_sil = px.line(
        sil_df,
        x="k_clusters",
        y="silhouette",
        markers=True,
        title="Silhouette score vs number of clusters",
    )
    fig_sil.update_layout(xaxis_title="k", yaxis_title="Silhouette score")
    st.plotly_chart(fig_sil, use_container_width=True)

    st.markdown("#### KMeans cluster overview")
    df_clusters = results["df_clean"].copy()
    if "topic_cluster" not in df_clusters.columns:
        st.info("Topic clustering results are not available for this run.")
    else:
        df_clusters["citedbycount_num"] = pd.to_numeric(
            df_clusters.get("citedbycount"), errors="coerce"
        )
        cluster_summary = (
            df_clusters.groupby("topic_cluster")
            .agg(
                papers=("topic_cluster", "size"),
                avg_citations=("citedbycount_num", "mean"),
            )
            .reset_index()
            .sort_values("papers", ascending=False)
        )
        st.dataframe(
            cluster_summary.head(20),
            use_container_width=True,
            column_config={"avg_citations": st.column_config.NumberColumn(format="%.2f")},
        )

        text_matrix = results["text_matrix"]
        pca = PCA(n_components=3)
        pca_result = pca.fit_transform(text_matrix.toarray())
        
        pca_df = pd.DataFrame(
            pca_result,
            columns=[f"PC{i+1}" for i in range(3)]
        )
        
        keyword_source = (
            df_clusters["comb_keywords"]
            if "comb_keywords" in df_clusters.columns
            else df_clusters.get("keywords", pd.Series(index=df_clusters.index, dtype=str))
        )
        keyword_source = keyword_source.fillna("")
        primary_keyword = keyword_source.apply(
            lambda text: text.split(" ")[0] if isinstance(text, str) and text else ""
        )

        fig_clusters_3d = px.scatter_3d(
            pca_df,
            x="PC1",
            y="PC2",
            z="PC3",
            color=df_clusters["topic_cluster"].astype(str),
            hover_name=df_clusters.get("sourcetitle"),
            hover_data={
                "topic_cluster": df_clusters["topic_cluster"].astype(str),
                "keyword": primary_keyword,
            },
            title="3D view of KMeans clusters (PCA-transformed TF-IDF features)",
        )
        fig_clusters_3d.update_layout(
            scene=dict(
                xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
                yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
                zaxis_title=f"PC3 ({pca.explained_variance_ratio_[2]:.1%} variance)",
            ),
            legend_title="Cluster",
        )
        st.plotly_chart(fig_clusters_3d, use_container_width=True)

        fig_clusters_2d = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color=df_clusters["topic_cluster"].astype(str),
            hover_name=df_clusters.get("sourcetitle"),
            hover_data={
                "topic_cluster": df_clusters["topic_cluster"].astype(str),
                "keyword": primary_keyword,
            },
            title="2D view of KMeans clusters (PCA-transformed TF-IDF features)",
        )
        fig_clusters_2d.update_layout(
            xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
            yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
            legend_title="Cluster",
        )
        st.plotly_chart(fig_clusters_2d, use_container_width=True)

    st.markdown("---")
    st.subheader("3. XGBoost performance")

    metrics_table = format_classification_report(results["report_dict"])
    st.dataframe(metrics_table, use_container_width=True)

    cm = results["cm"]
    fig_cm = ff.create_annotated_heatmap(
        z=cm.astype(float),
        x=["Pred 0", "Pred 1"],
        y=["True 0", "True 1"],
        colorscale="Blues",
        showscale=True,
    )
    fig_cm.update_layout(
        title="Confusion matrix",
        xaxis_title="Predicted label",
        yaxis_title="True label",
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("---")
    st.subheader("4. Feature importance")

    fi_df = results["feature_importance"]

    st.dataframe(fi_df.head(20), use_container_width=True)

    fig_fi = px.bar(
        fi_df.head(20),
        x="importance",
        y="feature",
        orientation="h",
        title="Top features by importance",
    )
    fig_fi.update_layout(
        yaxis={"categoryorder": "total ascending"},
        height=500,
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("---")
    st.subheader("5. Preview of cleaned data (df_clean)")
    st.dataframe(results["df_clean"].head(20), use_container_width=True)


def main():
    """Entry point when running `streamlit run aimodel.py`."""
    configure_page()
    run_models_page()


if __name__ == "__main__":
    main()
