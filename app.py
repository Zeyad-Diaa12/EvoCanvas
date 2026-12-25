"""Run with: python -m streamlit run app.py"""
from hashlib import sha256
from io import BytesIO
import json
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from cuckoo_search import CuckooPainter, SearchConfig
from image_utils import (
    encode_png,
    extract_palette,
    load_image,
    make_palette_strip,
    make_replay_gif,
    palette_to_hex,
    parse_hex_palette,
    prepare_preview,
)
from shapes import SHAPE_NAMES

st.set_page_config(page_title="EvoCanvas", layout="wide")


def reset_painter(target, palette, config, signature):
    st.session_state.painter = CuckooPainter(target, palette, config)
    st.session_state.signature = signature
    st.session_state.mode = "idle"
    st.session_state.cursor = 0
    st.session_state.gif_bytes = None
    st.session_state.pop("round_slider", None)


if "mode" not in st.session_state:
    st.session_state.mode = "idle"
if "cursor" not in st.session_state:
    st.session_state.cursor = 0
if "gif_bytes" not in st.session_state:
    st.session_state.gif_bytes = None


# --- Sidebar ---
with st.sidebar:
    st.header("Image")
    uploaded = st.file_uploader(
        "Upload a photo",
        type=["png", "jpg", "jpeg", "webp"],
        help="PNG, JPG, or WebP under 16 megapixels.",
    )

    st.divider()
    st.header("Canvas")
    max_edge = st.select_slider(
        "Resolution (px)",
        options=[32, 48, 64, 96, 128, 192, 256, 384, 512],
        value=256,
        help="Longest edge of the working canvas. Higher keeps logos and fine text much clearer.",
    )
    shape_family = st.selectbox(
        "Shape type",
        ["Mixed", *SHAPE_NAMES],
        help="Geometric shapes the algorithm can draw.",
    )
    palette_mode = st.radio(
        "Palette",
        ["Auto from image", "Custom hex"],
        horizontal=True,
    )
    if palette_mode == "Auto from image":
        num_colors = st.slider(
            "Colors",
            min_value=2,
            max_value=128,
            value=16,
            step=2,
            help="Number of dominant colors extracted from the uploaded image.",
        )
        custom_hex = ""
    else:
        custom_hex = st.text_area(
            "Hex colors",
            value="#091A32 #225B83 #6EABB7 #E5DCB8 #F77C55 #FFFFFF",
            help="1 to 128 six-digit hex codes separated by spaces or commas.",
        )
        num_colors = 16

    translucent = st.toggle(
        "Translucent shapes",
        value=True,
        help="When enabled, overlapping shapes blend smoothly to create intermediate colors.",
    )

    st.divider()
    st.header("Cuckoo Search")
    rounds = st.slider(
        "Painting rounds",
        min_value=10,
        max_value=2000,
        value=200,
        step=10,
        help="Total rounds to run. Each round adds at most one improving shape.",
    )
    num_nests = st.slider(
        "Nests (population size)",
        min_value=2,
        max_value=64,
        value=12,
        step=2,
        help="Candidate shapes tested in parallel per round. More nests improve quality but take longer.",
    )
    generations = st.slider(
        "Generations per round",
        min_value=1,
        max_value=15,
        value=2,
        step=1,
        help="How many Lévy-flight refinement loops run before picking the round's best shape.",
    )
    abandonment = st.slider(
        "Abandonment rate",
        min_value=0.0,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Fraction of worst nests discarded and replaced with fresh random shapes each generation.",
    )
    levy_scale = st.slider(
        "Lévy step size",
        min_value=0.1,
        max_value=5.0,
        value=1.0,
        step=0.1,
        help="How far a Lévy flight mutates position, size, rotation, and opacity. Small = fine tweaks; large = big jumps.",
    )
    seed = int(
        st.number_input(
            "Random seed",
            min_value=0,
            max_value=999999,
            value=42,
            help="Same seed and settings reproduce the exact same run.",
        )
    )

    config = SearchConfig(
        rounds=rounds,
        num_nests=num_nests,
        abandonment_rate=abandonment,
        generations_per_round=generations,
        shape_family=shape_family,
        seed=seed,
        translucent=translucent,
        levy_scale=levy_scale,
    )
    st.caption(
        f"{config.evals_per_round} shapes tested/round · "
        f"{config.nests_abandoned} abandoned/gen · "
        f"{config.total_evals:,} total"
    )

    st.divider()
    pace = st.select_slider(
        "Playback speed (rounds/update)",
        options=[1, 2, 4, 8, 16, 32],
        value=4,
        help="Only changes how fast the screen updates; does not affect the algorithm.",
    )


# --- Main Header ---
st.title("EvoCanvas")
st.caption("Upload an image and watch Cuckoo Search recreate it one geometric shape at a time.")

if uploaded is None:
    st.info("Upload a PNG, JPG, or WebP image from the sidebar to begin.")
    st.stop()


# --- Load Target & Build Engine ---
try:
    target = load_image(BytesIO(uploaded.getvalue()), max_edge=max_edge)
except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as err:
    st.error(f"Could not load image: {err}")
    st.stop()

if palette_mode == "Auto from image":
    palette = extract_palette(target, num_colors)
else:
    try:
        palette = parse_hex_palette(custom_hex)
    except ValueError as err:
        st.error(str(err))
        st.stop()

signature = (
    config,
    sha256(target.tobytes()).digest(),
    target.shape,
    palette.tobytes(),
)
if st.session_state.get("signature") != signature:
    reset_painter(target, palette, config, signature)

painter: CuckooPainter = st.session_state.painter
is_busy = st.session_state.mode != "idle"


# --- Controls ---
def toggle_run():
    if st.session_state.mode != "idle":
        st.session_state.mode = "idle"
    else:
        st.session_state.mode = "paint"
        st.session_state.cursor = painter.current_round
        st.session_state.gif_bytes = None


def step_once():
    painter.step()
    st.session_state.cursor = painter.current_round
    st.session_state.gif_bytes = None


def start_replay():
    st.session_state.mode = "replay"
    st.session_state.cursor = 0


def reset_run():
    reset_painter(target, palette, config, signature)


def scrub_changed():
    st.session_state.cursor = st.session_state.round_slider


def build_gif():
    st.session_state.gif_bytes = make_replay_gif(painter.frames)


b1, b2, b3, b4 = st.columns([1.4, 1, 1, 1])
main_label = (
    "Pause"
    if is_busy
    else ("Start painting" if painter.current_round == 0 else ("Resume" if not painter.is_finished else "Done"))
)
b1.button(main_label, type="primary", disabled=painter.is_finished and not is_busy, on_click=toggle_run, width="stretch")
b2.button("Step once", disabled=is_busy or painter.is_finished, on_click=step_once, width="stretch")
b3.button("Replay", disabled=is_busy or painter.current_round == 0, on_click=start_replay, width="stretch")
b4.button("Reset", on_click=reset_run, width="stretch")

v1, v2 = st.columns([1.2, 1])
middle_view = v1.radio(
    "Middle panel",
    options=["Latest trial", "Previous round"],
    horizontal=True,
)
chart_mode = v2.radio(
    "Chart metric",
    options=["MSE (error)", "PSNR (dB)"],
    horizontal=True,
)


# --- Live View ---
@st.fragment(run_every=0.18 if is_busy else None)
def live_view():
    if st.session_state.mode == "paint":
        for _ in range(min(pace, config.rounds - painter.current_round)):
            painter.step()
        st.session_state.cursor = painter.current_round
        if painter.is_finished:
            st.session_state.mode = "idle"
            st.rerun()
    elif st.session_state.mode == "replay":
        st.session_state.cursor = min(painter.current_round, st.session_state.cursor + pace)
        if st.session_state.cursor >= painter.current_round:
            st.session_state.mode = "idle"
            st.rerun()

    idx = st.session_state.cursor
    reviewing = idx != painter.current_round or st.session_state.mode == "replay"
    mse_val = painter.mse_history[idx]
    psnr_val = painter.psnr_history[idx]
    shapes_now = painter.logs[idx - 1].shapes_added if idx > 0 else 0
    reduction = 100.0 * (1.0 - mse_val / painter.mse_history[0]) if painter.mse_history[0] > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Round", f"{idx} / {config.rounds}")
    m2.metric("Shapes added", f"{shapes_now}")
    m3.metric("MSE (error)", f"{mse_val:,.1f}", f"-{reduction:.1f}%" if idx > 0 else None, delta_color="inverse")
    m4.metric("PSNR (quality)", "∞ dB" if np.isinf(psnr_val) else f"{psnr_val:.2f} dB")
    st.progress(idx / config.rounds)

    col_ref, col_mid, col_best = st.columns(3)
    with col_ref:
        st.subheader("Original")
        st.image(prepare_preview(painter.target), width="stretch")
        st.caption(f"{uploaded.name} ({painter.width} × {painter.height} px)")

    with col_mid:
        if middle_view == "Previous round" or reviewing:
            prev = max(0, idx - 1)
            st.subheader(f"Round {prev}")
            st.image(prepare_preview(painter.frames[prev]), width="stretch")
            st.caption("Previous step for comparison.")
        else:
            st.subheader("Latest trial")
            box = painter.last_trial_box if idx > 0 else None
            st.image(prepare_preview(painter.last_trial_image, box=box), width="stretch")
            if idx > 0:
                st.caption(f"{painter.last_trial_shape} · trial MSE {painter.last_trial_mse:,.1f}")
            else:
                st.caption("Gold box highlights a candidate shape tested during search.")

    with col_best:
        st.subheader(f"Painting (round {idx})")
        st.image(prepare_preview(painter.frames[idx]), width="stretch")
        st.caption(f"{reduction:.1f}% error reduced" if idx > 0 else "Blank white canvas")

    if idx > 0:
        if chart_mode == "PSNR (dB)":
            finite_psnr = [v if np.isfinite(v) else np.nan for v in painter.psnr_history[: idx + 1]]
            df = pd.DataFrame({"PSNR (dB)": finite_psnr})
        else:
            df = pd.DataFrame({"MSE": painter.mse_history[: idx + 1]})
        st.line_chart(df, height=220)

    st.caption(f"Active palette ({len(painter.palette)} colors)")
    st.image(make_palette_strip(painter.palette), width="stretch")


live_view()


# --- History Scrubber & Exports ---
if not is_busy and painter.current_round > 0:
    st.session_state.round_slider = st.session_state.cursor
    st.slider(
        "Inspect round",
        min_value=0,
        max_value=painter.current_round,
        key="round_slider",
        on_change=scrub_changed,
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.download_button(
        "PNG",
        data=encode_png(painter.frames[-1]),
        file_name="painting.png",
        mime="image/png",
        on_click="ignore",
        width="stretch",
    )
    e2.download_button(
        "CSV",
        data=painter.to_csv(),
        file_name="history.csv",
        mime="text/csv",
        on_click="ignore",
        width="stretch",
    )
    e3.download_button(
        "JSON",
        data=json.dumps(painter.to_recipe(), indent=2),
        file_name="shapes.json",
        mime="application/json",
        on_click="ignore",
        width="stretch",
    )
    if st.session_state.gif_bytes is None:
        e4.button("Prepare GIF", on_click=build_gif, width="stretch")
    else:
        e4.download_button(
            "Download GIF",
            data=st.session_state.gif_bytes,
            file_name="painting.gif",
            mime="image/gif",
            on_click="ignore",
            width="stretch",
        )


with st.expander("Palette hex codes"):
    st.code(" ".join(palette_to_hex(painter.palette)), language=None)
