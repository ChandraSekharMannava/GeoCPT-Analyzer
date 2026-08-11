import base64
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


st.set_page_config(
    page_title="GeoCPT Analyzer",
    page_icon="🧭",
    layout="wide",
)

SBT_COLORS = {
    "2 Organic / clay-like": "#6f4e37",
    "3 Clay to silty clay": "#8d6aa6",
    "4 Clayey silt to silty clay": "#bd9bc8",
    "5 Silty sand to sandy silt": "#c9aa61",
    "6 Clean sand to silty sand": "#e0cc6e",
    "7 Gravelly sand / dense sand": "#c98d33",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [
        str(c).strip().lower().replace(" ", "_").replace("-", "_")
        for c in out.columns
    ]

    aliases = {
        "depth": [
            "depth", "depth_ft", "depth_m", "z", "depth_bgs",
        ],
        "qt": [
            "qt", "qt_mpa", "qt_kpa", "qt_tsf", "qc", "qc_mpa",
            "qc_kpa", "qc_tsf", "tip", "tip_resistance", "cone_resistance",
        ],
        "fs": [
            "fs", "fs_kpa", "fs_mpa", "fs_tsf", "sleeve",
            "sleeve_friction", "friction",
        ],
        "u2": [
            "u2", "u", "u_2", "pore_pressure", "porepressure",
            "u2_kpa", "u2_psi",
        ],
    }

    rename = {}
    for target, names in aliases.items():
        for name in names:
            if name in out.columns:
                rename[name] = target
                break
    return out.rename(columns=rename)


def to_metric(
    df: pd.DataFrame,
    depth_unit: str,
    qt_unit: str,
    fs_unit: str,
    u_unit: str,
) -> pd.DataFrame:
    d = df.copy()

    depth = pd.to_numeric(d["depth"], errors="coerce")
    d["depth_m"] = depth * 0.3048 if depth_unit == "ft" else depth

    qt = pd.to_numeric(d["qt"], errors="coerce")
    qt_factors = {
        "MPa": 1000.0,
        "kPa": 1.0,
        "tsf": 95.7605,
        "psi": 6.89476,
    }
    d["qt_kpa"] = qt * qt_factors[qt_unit]

    fs = pd.to_numeric(d["fs"], errors="coerce")
    fs_factors = {
        "kPa": 1.0,
        "MPa": 1000.0,
        "tsf": 95.7605,
        "psi": 6.89476,
    }
    d["fs_kpa"] = fs * fs_factors[fs_unit]

    if "u2" in d.columns:
        u = pd.to_numeric(d["u2"], errors="coerce")
        u_factors = {
            "kPa": 1.0,
            "psi": 6.89476,
            "tsf": 95.7605,
        }
        d["u2_kpa"] = u * u_factors[u_unit]

    return d


def robertson_sbtn(
    df: pd.DataFrame,
    gamma_kn_m3: float,
    groundwater_depth_m: float,
) -> pd.DataFrame:
    """
    Robertson-style normalized CPT screening.

    Uses total/effective overburden stress, normalized cone resistance Qtn,
    normalized friction ratio Fr and the Ic soil behavior index, including an
    iterative stress exponent n.

    This is intended for screening/visualization and not as a substitute for
    project-specific geotechnical design.
    """
    d = df.copy().sort_values("depth_m").reset_index(drop=True)

    pa = 100.0  # kPa
    gamma_w = 9.81  # kN/m3

    z = d["depth_m"].clip(lower=0).to_numpy(dtype=float)
    sigma_v = gamma_kn_m3 * z
    u0 = gamma_w * np.maximum(z - groundwater_depth_m, 0.0)
    sigma_eff = np.maximum(sigma_v - u0, 1.0)

    qt = d["qt_kpa"].to_numpy(dtype=float)
    fs = d["fs_kpa"].to_numpy(dtype=float)
    net_q = np.maximum(qt - sigma_v, 1.0)

    # Raw friction ratio from qt
    rf = 100.0 * fs / np.maximum(qt, 1.0)

    # Normalized friction ratio using net cone resistance
    fr = 100.0 * fs / net_q

    n = np.full_like(qt, 0.5, dtype=float)
    ic = np.full_like(qt, 2.6, dtype=float)

    for _ in range(25):
        qtn = (net_q / pa) * (pa / sigma_eff) ** n
        qtn = np.maximum(qtn, 0.1)

        fr_safe = np.maximum(fr, 0.01)
        ic_new = np.sqrt(
            (3.47 - np.log10(qtn)) ** 2
            + (np.log10(fr_safe) + 1.22) ** 2
        )

        n_new = 0.381 * ic_new + 0.05 * (sigma_eff / pa) - 0.15
        n_new = np.clip(n_new, 0.0, 1.0)

        if np.nanmax(np.abs(ic_new - ic)) < 1e-4:
            ic = ic_new
            n = n_new
            break

        ic = ic_new
        n = n_new

    qtn = (net_q / pa) * (pa / sigma_eff) ** n
    qtn = np.maximum(qtn, 0.1)

    sbt = []
    for value in ic:
        if not np.isfinite(value):
            sbt.append("Unclassified")
        elif value > 3.60:
            sbt.append("2 Organic / clay-like")
        elif value > 2.95:
            sbt.append("3 Clay to silty clay")
        elif value > 2.60:
            sbt.append("4 Clayey silt to silty clay")
        elif value > 2.05:
            sbt.append("5 Silty sand to sandy silt")
        elif value > 1.31:
            sbt.append("6 Clean sand to silty sand")
        else:
            sbt.append("7 Gravelly sand / dense sand")

    d["sigma_v_kpa"] = sigma_v
    d["sigma_eff_kpa"] = sigma_eff
    d["Rf_pct"] = rf
    d["Fr_pct"] = fr
    d["Qtn"] = qtn
    d["Ic"] = ic
    d["SBTn"] = sbt

    if "u2_kpa" in d.columns:
        d["Bq"] = (d["u2_kpa"] - u0) / net_q
    else:
        d["Bq"] = np.nan

    # Screening flag only; this is NOT a sensitivity classification.
    d["review_flag"] = (
        ((d["Ic"] >= 2.95) & (d["Qtn"] < 20))
        | ((d["Bq"].fillna(0.0) > 0.6) & (d["Ic"] >= 2.60))
    )

    return d


def profile_figure(
    df: pd.DataFrame,
    x_col: str,
    title: str,
    unit: str,
):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df["depth_display"],
            mode="lines",
            line=dict(width=2),
            hovertemplate=(
                f"{title}: %{{x:.3g}} {unit}<br>"
                "Depth: %{y:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_yaxes(
        autorange="reversed",
        title=f"Depth ({st.session_state.depth_label})",
        showgrid=True,
    )
    fig.update_xaxes(
        title=f"{title} ({unit})",
        showgrid=True,
    )
    fig.update_layout(
        height=640,
        margin=dict(l=20, r=10, t=45, b=20),
        showlegend=False,
        title=title,
    )
    return fig


def stratigraphy_figure(df: pd.DataFrame):
    fig = go.Figure()

    y = df["depth_display"].to_numpy(dtype=float)
    if len(y) == 1:
        tops = np.array([0.0])
        bottoms = np.array([max(y[0], 0.1)])
    else:
        mid = (y[:-1] + y[1:]) / 2.0
        tops = np.r_[0.0, mid]
        last_half = max((y[-1] - y[-2]) / 2.0, 0.1)
        bottoms = np.r_[mid, y[-1] + last_half]

    for top, bottom, sbt in zip(tops, bottoms, df["SBTn"]):
        fig.add_shape(
            type="rect",
            x0=0,
            x1=1,
            y0=top,
            y1=bottom,
            line=dict(width=0.3, color="#444444"),
            fillcolor=SBT_COLORS.get(sbt, "#aaaaaa"),
        )

    # Invisible points provide hover labels.
    fig.add_trace(
        go.Scatter(
            x=np.full(len(df), 0.5),
            y=df["depth_display"],
            mode="markers",
            marker=dict(opacity=0),
            text=df["SBTn"],
            hovertemplate=(
                "Depth: %{y:.2f}<br>"
                "SBTn: %{text}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(
        autorange="reversed",
        title=f"Depth ({st.session_state.depth_label})",
    )
    fig.update_layout(
        height=640,
        margin=dict(l=20, r=10, t=45, b=20),
        title="SBTn column",
    )
    return fig


def pdf_to_images(pdf_bytes: bytes, max_pages: int = 5):
    if fitz is None:
        raise RuntimeError("PyMuPDF is unavailable.")

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []

    for page_number in range(min(len(doc), max_pages)):
        page = doc.load_page(page_number)
        pix = page.get_pixmap(
            matrix=fitz.Matrix(1.7, 1.7),
            alpha=False,
        )
        images.append(pix.tobytes("png"))

    return images


def parse_json_text(text: str):
    text = text.strip()

    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        re.S,
    )
    if fenced:
        text = fenced.group(1)
    else:
        obj = re.search(r"(\{.*\})", text, re.S)
        if obj:
            text = obj.group(1)

    return json.loads(text)


def ai_extract_cpt(
    image_bytes_list,
    api_key: str,
    model: str,
):
    """
    Uses OpenAI image inputs to extract readable CPT curves.

    The extracted table is always shown to the user for review before analysis.
    """
    if OpenAI is None:
        raise RuntimeError("The openai Python package is not installed.")

    client = OpenAI(api_key=api_key)

    prompt = """
You are digitizing a CPT/CPTu engineering report graph.

Extract measured CPT data only. Do not digitize grid lines, axes, labels,
hydrostatic/reference lines, or decorative curves.

Return JSON only in exactly this shape:
{
  "depth_unit": "ft or m",
  "qt_unit": "tsf or MPa or kPa or psi",
  "fs_unit": "tsf or MPa or kPa or psi",
  "u2_unit": "psi or kPa or tsf or null",
  "confidence": 0.0,
  "notes": "short extraction notes",
  "points": [
    {"depth": 0.0, "qt": 0.0, "fs": 0.0, "u2": null}
  ]
}

Requirements:
- Read the graph axes and units from the image.
- Digitize qt/cone resistance and fs/sleeve friction at practical regular
  depth intervals based on graph resolution.
- Add extra points at obvious sharp layer transitions.
- If measured pore pressure u2 is readable, extract it too.
- If a separate blue/reference/hydrostatic pore-pressure line is present,
  do NOT use that as measured pore pressure.
- If Rf is plotted, use it as a consistency check only; qt and fs are primary.
- Do not invent values outside readable graph ranges.
- If any curve cannot be read reliably, explain that in "notes".
- Keep only depths where qt and fs can both be read.
"""

    content = [
        {
            "type": "input_text",
            "text": prompt,
        }
    ]

    for image_bytes in image_bytes_list:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        content.append(
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{b64}",
                "detail": "high",
            }
        )

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": content,
            }
        ],
    )

    return parse_json_text(response.output_text)


def design_recommendations(
    df: pd.DataFrame,
    foundation_type: str,
    width_m: float,
    length_m: float,
    embedment_m: float,
    vertical_load_kn: float,
    allowable_settlement_mm: float,
    horizontal_load_kn: float,
    moment_knm: float,
):
    recommendations = []

    area = max(width_m * length_m, 0.01)
    q_service = vertical_load_kn / area

    influence_bottom = embedment_m + 2.0 * width_m

    zone = df[
        (df["depth_m"] >= embedment_m)
        & (df["depth_m"] <= influence_bottom)
    ]

    weak_zone = zone[
        (zone["Qtn"] < 20)
        | (zone["Ic"] > 2.95)
    ]

    if foundation_type in [
        "Isolated footing",
        "Strip footing",
        "Mat / raft",
    ]:
        if not weak_zone.empty:
            recommendations.append(
                "Fine-grained and/or low-normalized-resistance CPT behavior "
                "occurs within the simplified shallow-foundation influence "
                "zone (approximately Df to Df + 2B). Perform project-specific "
                "bearing and settlement calculations before selecting an "
                "allowable bearing pressure. Depending on continuity and "
                "settlement demand, compare over-excavation, improvement, "
                "raft, or deep-foundation alternatives."
            )
        else:
            recommendations.append(
                "The simplified screening does not show a dominant weak "
                "fine-grained interval within approximately Df + 2B. "
                "Project-specific bearing and settlement calculations are "
                "still required before design values are issued."
            )
    else:
        dense = df[
            (df["Qtn"] > 80)
            & (df["Ic"] < 2.05)
        ]
        if not dense.empty:
            recommendations.append(
                "A dense sand-like interval is present in the analyzed "
                "profile. Evaluate this interval as a candidate deep-"
                "foundation bearing and/or shaft-resistance zone using the "
                "selected pile/shaft method, geometry, installation method, "
                "group configuration, and applicable resistance factors."
            )
        else:
            recommendations.append(
                "No clear continuous dense sand-like bearing interval is "
                "identified by this simplified screening. Deep-foundation "
                "recommendations require pile/shaft geometry and a "
                "project-specific CPT capacity method."
            )

    if df["review_flag"].any():
        recommendations.append(
            "One or more fine-grained / low-Qtn intervals are flagged for "
            "additional review. This is NOT a conclusion that the soil is "
            "sensitive. Review CPTu pore-pressure response, dissipation "
            "testing, sampling, vane shear, and/or laboratory data as "
            "appropriate."
        )

    if horizontal_load_kn > 0 or moment_knm > 0:
        recommendations.append(
            "Lateral load and/or moment is present. Add load application "
            "height, foundation/pile stiffness, fixity, group layout, and "
            "lateral soil-response parameters before lateral design "
            "recommendations are made."
        )

    recommendations.append(
        f"The entered service contact pressure is approximately "
        f"{q_service:.1f} kPa and the entered settlement criterion is "
        f"{allowable_settlement_mm:.1f} mm. These are screening inputs, "
        f"not an allowable bearing-capacity determination."
    )

    recommendations.append(
        "Before final design, confirm CPT datum/elevation, groundwater, "
        "grading and fill history, nearby borings/laboratory results, "
        "structural load combinations, seismic/liquefaction criteria, "
        "and applicable local code requirements."
    )

    return recommendations, q_service


st.title("GeoCPT Analyzer")
st.caption(
    "Interactive CPT/CPTu profiling, Robertson-style SBTn screening, "
    "stratigraphy, document/image extraction, and preliminary "
    "foundation-design input workflow."
)

with st.sidebar:
    st.header("Project settings")

    display_unit = st.radio(
        "Display depth",
        ["ft", "m"],
        horizontal=True,
    )

    gamma = st.number_input(
        "Total unit weight γ (kN/m³)",
        min_value=10.0,
        max_value=30.0,
        value=18.0,
        step=0.1,
    )

    groundwater_display = st.number_input(
        f"Groundwater depth ({display_unit})",
        min_value=0.0,
        value=6.0 if display_unit == "ft" else 2.0,
        step=0.1,
    )

    groundwater_m = (
        groundwater_display * 0.3048
        if display_unit == "ft"
        else groundwater_display
    )

    st.markdown("---")
    st.caption(
        "CSV/Excel analysis works without an AI key. PDF/image graph "
        "digitization requires OPENAI_API_KEY in Streamlit Secrets."
    )


def read_secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return os.getenv(name, default)


api_key = read_secret("OPENAI_API_KEY", "")
model_name = read_secret("OPENAI_MODEL", "gpt-5")


tab_import, tab_analysis, tab_design, tab_method = st.tabs(
    [
        "1 · Import",
        "2 · CPT analysis",
        "3 · Design screening",
        "4 · Method & notes",
    ]
)


with tab_import:
    st.subheader("Import CPT data")

    uploaded = st.file_uploader(
        "Upload CSV, Excel, PDF, PNG or JPG",
        type=[
            "csv", "xlsx", "xls",
            "pdf",
            "png", "jpg", "jpeg",
        ],
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        depth_unit = st.selectbox(
            "Depth unit",
            ["ft", "m"],
        )
    with c2:
        qt_unit = st.selectbox(
            "qt / qc unit",
            ["tsf", "MPa", "kPa", "psi"],
        )
    with c3:
        fs_unit = st.selectbox(
            "fs unit",
            ["tsf", "kPa", "MPa", "psi"],
        )
    with c4:
        u_unit = st.selectbox(
            "u₂ unit",
            ["psi", "kPa", "tsf"],
        )

    if uploaded is not None:
        suffix = uploaded.name.lower().split(".")[-1]

        if suffix == "csv":
            raw = pd.read_csv(uploaded)
            st.session_state["raw_df"] = raw
            st.success(
                f"Loaded {len(raw):,} rows from {uploaded.name}."
            )

        elif suffix in ["xlsx", "xls"]:
            raw = pd.read_excel(uploaded)
            st.session_state["raw_df"] = raw
            st.success(
                f"Loaded {len(raw):,} rows from {uploaded.name}."
            )

        elif suffix in ["png", "jpg", "jpeg"]:
            image_bytes = uploaded.getvalue()

            st.image(
                image_bytes,
                caption=uploaded.name,
                use_container_width=True,
            )

            if st.button(
                "Extract CPT curves from image",
                type="primary",
            ):
                if not api_key:
                    st.error(
                        "Image extraction is ready, but OPENAI_API_KEY is "
                        "not configured. Add it in Streamlit → App settings "
                        "→ Secrets. CSV/Excel analysis works without it."
                    )
                else:
                    with st.spinner(
                        "Reading axes and digitizing CPT curves..."
                    ):
                        try:
                            result = ai_extract_cpt(
                                [image_bytes],
                                api_key,
                                model_name,
                            )
                            points = pd.DataFrame(
                                result.get("points", [])
                            )

                            if points.empty:
                                st.error(
                                    "No reliable CPT points were extracted."
                                )
                            else:
                                st.session_state["raw_df"] = points
                                st.session_state["ai_units"] = result

                                confidence = float(
                                    result.get("confidence", 0.0)
                                )

                                st.success(
                                    f"Extracted {len(points)} points · "
                                    f"confidence {confidence:.0%}."
                                )

                                if result.get("notes"):
                                    st.info(result["notes"])

                        except Exception as exc:
                            st.exception(exc)

        elif suffix == "pdf":
            pdf_bytes = uploaded.getvalue()

            st.info(
                "PDF selected. The app renders the first report pages and "
                "passes them through the same graph-extraction workflow."
            )

            if st.button(
                "Extract CPT curves from PDF",
                type="primary",
            ):
                if not api_key:
                    st.error(
                        "PDF graph extraction is ready, but "
                        "OPENAI_API_KEY is not configured. Add it in "
                        "Streamlit → App settings → Secrets."
                    )
                elif fitz is None:
                    st.error(
                        "PDF rendering package is unavailable."
                    )
                else:
                    with st.spinner(
                        "Rendering PDF and extracting CPT curves..."
                    ):
                        try:
                            images = pdf_to_images(
                                pdf_bytes,
                                max_pages=5,
                            )

                            result = ai_extract_cpt(
                                images,
                                api_key,
                                model_name,
                            )

                            points = pd.DataFrame(
                                result.get("points", [])
                            )

                            if points.empty:
                                st.error(
                                    "No reliable CPT points were extracted."
                                )
                            else:
                                st.session_state["raw_df"] = points
                                st.session_state["ai_units"] = result

                                confidence = float(
                                    result.get("confidence", 0.0)
                                )

                                st.success(
                                    f"Extracted {len(points)} points · "
                                    f"confidence {confidence:.0%}."
                                )

                                if result.get("notes"):
                                    st.info(result["notes"])

                        except Exception as exc:
                            st.exception(exc)

    if "ai_units" in st.session_state:
        ai_units = st.session_state["ai_units"]

        depth_unit = ai_units.get("depth_unit") or depth_unit
        qt_unit = ai_units.get("qt_unit") or qt_unit
        fs_unit = ai_units.get("fs_unit") or fs_unit

        if ai_units.get("u2_unit"):
            u_unit = ai_units["u2_unit"]

    if "raw_df" in st.session_state:
        st.markdown("#### Review imported / extracted data")

        st.caption(
            "Always review graph-extracted values before analysis. "
            "You can edit cells, add rows, or delete rows."
        )

        edited = st.data_editor(
            st.session_state["raw_df"],
            num_rows="dynamic",
            use_container_width=True,
            key="cpt_editor",
        )

        if st.button(
            "Use reviewed data for analysis",
            type="primary",
        ):
            normalized = normalize_columns(edited)

            missing = [
                col
                for col in ["depth", "qt", "fs"]
                if col not in normalized.columns
            ]

            if missing:
                st.error(
                    "Missing required columns after automatic column "
                    "matching: "
                    + ", ".join(missing)
                    + ". Rename the columns to depth, qt, and fs."
                )
            else:
                metric = to_metric(
                    normalized,
                    depth_unit,
                    qt_unit,
                    fs_unit,
                    u_unit,
                )

                metric = metric.dropna(
                    subset=[
                        "depth_m",
                        "qt_kpa",
                        "fs_kpa",
                    ]
                )

                metric = metric[
                    (metric["depth_m"] >= 0)
                    & (metric["qt_kpa"] > 0)
                    & (metric["fs_kpa"] >= 0)
                ]

                if metric.empty:
                    st.error(
                        "No valid numeric CPT rows remain after "
                        "unit conversion."
                    )
                else:
                    analyzed = robertson_sbtn(
                        metric,
                        gamma,
                        groundwater_m,
                    )

                    depth_factor = (
                        3.28084
                        if display_unit == "ft"
                        else 1.0
                    )

                    analyzed["depth_display"] = (
                        analyzed["depth_m"]
                        * depth_factor
                    )

                    st.session_state["depth_label"] = (
                        display_unit
                    )

                    st.session_state["cpt_df"] = analyzed

                    st.success(
                        "Profile analyzed. Open the CPT analysis tab."
                    )


with tab_analysis:
    if "cpt_df" not in st.session_state:
        st.info(
            "Import and approve CPT data first."
        )
    else:
        d = st.session_state["cpt_df"]

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Points",
            f"{len(d):,}",
        )
        m2.metric(
            "Max depth",
            (
                f"{d['depth_display'].max():.1f} "
                f"{st.session_state['depth_label']}"
            ),
        )
        m3.metric(
            "Median qt",
            f"{d['qt_kpa'].median() / 1000.0:.2f} MPa",
        )
        m4.metric(
            "Review flags",
            int(d["review_flag"].sum()),
        )

        p1, p2, p3, p4 = st.columns(4)

        p1.plotly_chart(
            profile_figure(
                d,
                "qt_kpa",
                "qt",
                "kPa",
            ),
            use_container_width=True,
        )

        p2.plotly_chart(
            profile_figure(
                d,
                "fs_kpa",
                "fs",
                "kPa",
            ),
            use_container_width=True,
        )

        p3.plotly_chart(
            profile_figure(
                d,
                "Rf_pct",
                "Rf",
                "%",
            ),
            use_container_width=True,
        )

        p4.plotly_chart(
            stratigraphy_figure(d),
            use_container_width=True,
        )

        st.markdown(
            "#### Normalized CPT parameters"
        )

        columns = [
            "depth_display",
            "qt_kpa",
            "fs_kpa",
            "Rf_pct",
            "Qtn",
            "Fr_pct",
            "Ic",
            "SBTn",
            "review_flag",
        ]

        if "u2_kpa" in d.columns:
            columns.insert(3, "u2_kpa")
            columns.insert(-2, "Bq")

        view = d[columns].copy()

        view = view.rename(
            columns={
                "depth_display":
                    f"depth_{st.session_state['depth_label']}"
            }
        )

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download analyzed CSV",
            d.to_csv(index=False).encode("utf-8"),
            file_name="GeoCPT_analyzed_profile.csv",
            mime="text/csv",
        )

        if d["review_flag"].any():
            flagged = d[d["review_flag"]]

            st.warning(
                "Additional-review behavior is present at "
                f"{len(flagged)} data point(s), approximately from "
                f"{flagged['depth_display'].min():.1f} to "
                f"{flagged['depth_display'].max():.1f} "
                f"{st.session_state['depth_label']}. "
                "This is a screening flag, not a conclusion that "
                "the soil is sensitive."
            )


with tab_design:
    if "cpt_df" not in st.session_state:
        st.info(
            "Analyze a CPT profile first."
        )
    else:
        st.subheader(
            "Foundation / design screening inputs"
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            foundation_type = st.selectbox(
                "Foundation type",
                [
                    "Isolated footing",
                    "Strip footing",
                    "Mat / raft",
                    "Driven pile",
                    "Drilled shaft",
                ],
            )

            width_display = st.number_input(
                f"Foundation width B ({display_unit})",
                min_value=0.1,
                value=6.0 if display_unit == "ft" else 2.0,
                step=0.1,
            )

            length_display = st.number_input(
                f"Foundation length L ({display_unit})",
                min_value=0.1,
                value=6.0 if display_unit == "ft" else 2.0,
                step=0.1,
            )

        with c2:
            embedment_display = st.number_input(
                f"Embedment depth Df ({display_unit})",
                min_value=0.0,
                value=4.0 if display_unit == "ft" else 1.2,
                step=0.1,
            )

            vertical_load_kips = st.number_input(
                "Service vertical load (kips)",
                min_value=0.0,
                value=180.0,
                step=5.0,
            )

            allowable_settlement_in = st.number_input(
                "Allowable settlement (in)",
                min_value=0.0,
                value=1.0,
                step=0.1,
            )

        with c3:
            horizontal_load_kips = st.number_input(
                "Horizontal load (kips)",
                min_value=0.0,
                value=0.0,
                step=1.0,
            )

            moment_kipft = st.number_input(
                "Moment (kip-ft)",
                min_value=0.0,
                value=0.0,
                step=10.0,
            )

            structure_type = st.text_input(
                "Structure / equipment type",
                placeholder=(
                    "e.g., warehouse column, tank, bridge pier"
                ),
            )

        if st.button(
            "Generate preliminary recommendations",
            type="primary",
        ):
            length_factor = (
                0.3048
                if display_unit == "ft"
                else 1.0
            )

            width_m = width_display * length_factor
            length_m = length_display * length_factor
            embedment_m = embedment_display * length_factor

            vertical_load_kn = (
                vertical_load_kips * 4.44822
            )
            allowable_settlement_mm = (
                allowable_settlement_in * 25.4
            )
            horizontal_load_kn = (
                horizontal_load_kips * 4.44822
            )
            moment_knm = (
                moment_kipft * 1.35582
            )

            recs, q_service = design_recommendations(
                st.session_state["cpt_df"],
                foundation_type,
                width_m,
                length_m,
                embedment_m,
                vertical_load_kn,
                allowable_settlement_mm,
                horizontal_load_kn,
                moment_knm,
            )

            st.metric(
                "Entered service contact pressure",
                f"{q_service:.1f} kPa",
            )

            if structure_type:
                st.write(
                    f"**Structure:** {structure_type}"
                )

            for i, rec in enumerate(recs, 1):
                st.write(
                    f"**{i}.** {rec}"
                )

            st.error(
                "Preliminary screening only — not a sealed geotechnical "
                "design. Bearing capacity, settlement, liquefaction, pile "
                "capacity, and sensitive-soil conclusions require "
                "project-specific engineering review."
            )


with tab_method:
    st.subheader(
        "Method and limitations"
    )

    st.markdown(
        """
- **Rf** is calculated from measured sleeve friction and cone resistance:
  `Rf = fs / qt × 100` after consistent unit conversion.
- Normalized interpretation uses total/effective overburden stress,
  normalized cone resistance **Qtn**, normalized friction **Fr**, and
  the Robertson soil behavior index **Ic**, with an iterative stress exponent.
- The displayed Ic bands provide common zones **2–7** as a screening tool.
  Unusual/sensitive and very stiff behavior require additional criteria and
  should not be assigned from Ic alone.
- CPT **soil behavior type is not the same as USCS soil classification**.
- Image/PDF extraction is always followed by an editable review table because
  graph digitization has uncertainty.
- Final foundation, liquefaction, settlement, pile-capacity, and sensitive-soil
  recommendations require the original investigation, site conditions, and an
  appropriately qualified geotechnical engineer.
        """
    )

    st.markdown(
        """
**Reference basis**

P.K. Robertson (2009), *Interpretation of cone penetration tests —
a unified approach*, Canadian Geotechnical Journal 46(11), together with
Robertson CPT soil-behavior-type guidance and subsequent updates.
        """
    )
