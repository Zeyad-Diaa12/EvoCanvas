"""Run with: python -m streamlit run app.py"""
from hashlib import sha256
from io import BytesIO
import math

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from cuckoo_search import CuckooPainter, SearchConfig
from image_utils import (
    enlarge,
    extract_palette,
    load_image,
    palette_strip,
    palette_to_hex,
    parse_hex_palette,
)
from shapes import SHAPE_NAMES, paint_shape, shape_box

DEFAULT_COLORS = "#091A32 #225B83 #6EABB7 #E5DCB8 #F77C55 #FFFFFF"
CHARTS = {
    "MSE": ("mse", "MSE"),
    "PSNR": ("psnr", "PSNR (dB)"),
    "Time": ("seconds", "Search time (s)"),
}

st.set_page_config(page_title="EvoCanvas", layout="wide")
state = st.session_state


def new_painter(target, palette, config):
    state.painter = CuckooPainter(target, palette, config)
    state.mode = "idle"
    state.cursor = 0


with st.sidebar:
    st.header("Image")
    uploaded = st.file_uploader(
        "Upload a photo", type=["png", "jpg", "jpeg", "webp"], help="PNG, JPG or WebP under 16 megapixels."
    )

    st.divider()
    st.header("Canvas")
    max_edge = st.select_slider(
        "Resolution (px)",
        options=[32, 48, 64, 96, 128, 192, 256, 384, 512],
        value=256,
        help="Longest side of the canvas. Higher is sharper but slower.",
    )
    shape_family = st.selectbox("Shape type", ["Mixed", *SHAPE_NAMES])
    custom_palette = st.radio("Palette", ["Auto from image", "Custom hex"], horizontal=True) == "Custom hex"
    if custom_palette:
        hex_colors = st.text_area("Hex colors", DEFAULT_COLORS, help="1 to 128 codes, separated by spaces or commas.")
    else:
        num_colors = st.slider("Colors", 2, 128, 16, step=2, help="How many main colors to take from the image.")
    translucent = st.toggle("Translucent shapes", True, help="Let overlapping shapes mix their colors.")

    st.divider()
    st.header("Cuckoo Search")
    config = SearchConfig(
        rounds=st.slider("Painting rounds", 10, 2000, 200, step=10, help="Each round adds at most one shape."),
        num_nests=st.slider("Nests", 2, 64, 12, step=2, help="How many shapes compete in a round."),
        generations_per_round=st.slider(
            "Generations per round", 1, 20, 10, help="More generations give better shapes but take longer."
        ),
        abandonment_rate=st.slider(
            "Abandonment rate", 0.0, 0.8, 0.25, step=0.05, help="Share of the worst nests replaced in each generation."
        ),
        best_parent_rate=st.slider(
            "Eggs from the best nest", 0.0, 1.0, 0.5, step=0.05, help="The other eggs start from a random nest."
        ),
        shrink_steps=st.toggle("Shrink steps", True, help="Take smaller steps in later generations."),
        levy_scale=st.slider("Lévy step size", 0.1, 5.0, 1.0, step=0.1, help="How far an egg can move from its parent."),
        shape_family=shape_family,
        translucent=translucent,
        seed=st.number_input("Random seed", 0, 999999, 42, help="The same seed gives the same painting."),
    )
    st.caption(f"{config.evals_per_round} shapes tried per round, {config.evals_per_round * config.rounds:,} in total")

    st.divider()
    pace = st.select_slider(
        "Playback speed (rounds per update)", options=[1, 2, 4, 8, 16, 32], value=4, help="Only changes the display."
    )


st.title("EvoCanvas")
st.caption("Upload an image and watch Cuckoo Search recreate it one shape at a time.")

if uploaded is None:
    st.info("Upload a PNG, JPG or WebP image from the sidebar to begin.")
    st.stop()

try:
    target = load_image(BytesIO(uploaded.getvalue()), max_edge)
    palette = parse_hex_palette(hex_colors) if custom_palette else extract_palette(target, num_colors)
except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as err:
    st.error(str(err))
    st.stop()

signature = (config, target.shape, sha256(target.tobytes()).digest(), palette.tobytes())
if state.get("signature") != signature:
    new_painter(target, palette, config)
    state.signature = signature

painter = state.painter
is_busy = state.mode != "idle"


def start_or_pause():
    state.mode = "idle" if state.mode != "idle" else "paint"
    state.cursor = painter.current_round


def step_once():
    painter.step()
    state.cursor = painter.current_round


def start_replay():
    state.mode = "replay"
    state.cursor = 0


def show_picked_round():
    state.cursor = state.picked_round


if is_busy:
    main_label = "Pause"
elif painter.is_finished:
    main_label = "Done"
elif painter.current_round > 0:
    main_label = "Resume"
else:
    main_label = "Start painting"

start, step, replay, reset = st.columns([1.4, 1, 1, 1])
start.button(
    main_label,
    type="primary",
    disabled=painter.is_finished and not is_busy,
    on_click=start_or_pause,
    width="stretch",
)
step.button("Step once", disabled=is_busy or painter.is_finished, on_click=step_once, width="stretch")
replay.button("Replay", disabled=is_busy or painter.current_round == 0, on_click=start_replay, width="stretch")
reset.button("Reset", on_click=new_painter, args=(target, palette, config), width="stretch")

left, right = st.columns(2)
show_trial = left.radio("Middle panel", ["Latest trial", "Previous round"], horizontal=True) == "Latest trial"
chart = right.radio("Chart", list(CHARTS), horizontal=True)


def advance():
    """Move the painting or the replay forward by a few rounds."""
    if state.mode == "paint":
        for _ in range(pace):
            painter.step()
        state.cursor = painter.current_round
        finished = painter.is_finished
    else:
        state.cursor = min(painter.current_round, state.cursor + pace)
        finished = state.cursor == painter.current_round

    if finished:
        state.mode = "idle"
        st.rerun()


def show_numbers(result, reduction):
    columns = st.columns(6)
    columns[0].metric("Round", f"{result.round} / {config.rounds}")
    columns[1].metric("Shapes added", result.shapes)
    columns[2].metric("Shapes tried", f"{result.evaluations:,}")
    columns[3].metric("Search time", f"{result.seconds:.1f} s")
    columns[4].metric("MSE", f"{result.mse:,.1f}", f"-{reduction:.1f}%" if result.round else None, delta_color="inverse")
    columns[5].metric("PSNR", "∞" if math.isinf(result.psnr) else f"{result.psnr:.2f} dB")
    st.progress(result.round / config.rounds)


def show_trial_shape(before):
    """Show the last egg of the round on top of the canvas it was tried on."""
    egg = painter.last_egg
    picture = before.copy()
    paint_shape(picture, egg.shape, egg.color)
    st.subheader("Latest trial")
    st.image(enlarge(picture, box=shape_box(egg.shape, painter.height, painter.width)), width="stretch")
    st.caption(f"{egg.shape.kind}, MSE {egg.mse:,.1f}")


@st.fragment(run_every=0.18 if is_busy else None)
def live_view():
    if state.mode != "idle":
        advance()

    result = painter.history[state.cursor]
    start_mse = painter.history[0].mse
    reduction = 100 * (1 - result.mse / start_mse) if start_mse else 0
    show_numbers(result, reduction)

    original, middle, painting = st.columns(3)
    with original:
        st.subheader("Original")
        st.image(enlarge(painter.target), width="stretch")
        st.caption(f"{uploaded.name} ({painter.width} × {painter.height} px)")

    with middle:
        previous = max(0, state.cursor - 1)
        before = painter.canvas_at(previous)
        is_latest = 0 < state.cursor == painter.current_round and state.mode != "replay"
        if show_trial and is_latest:
            show_trial_shape(before)
        else:
            st.subheader(f"Round {previous}")
            st.image(enlarge(before), width="stretch")
            st.caption("The canvas one round earlier.")

    with painting:
        st.subheader(f"Painting (round {state.cursor})")
        st.image(enlarge(painter.canvas_at(state.cursor)), width="stretch")
        st.caption(f"{reduction:.1f}% of the error removed")

    if state.cursor > 0:
        field, label = CHARTS[chart]
        values = [getattr(r, field) for r in painter.history[: state.cursor + 1]]
        st.line_chart(pd.DataFrame({label: values}), height=220)

    st.caption(f"Palette ({len(painter.palette)} colors)")
    st.image(palette_strip(painter.palette), width="stretch")


live_view()


if not is_busy and painter.current_round > 0:
    state.picked_round = state.cursor
    st.slider("Inspect round", 0, painter.current_round, key="picked_round", on_change=show_picked_round)

with st.expander("Palette hex codes"):
    st.code(" ".join(palette_to_hex(painter.palette)), language=None)
