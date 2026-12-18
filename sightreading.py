"""
Sight Reading Tester 🎹



There are 4 levels:
  1. C major, single notes (easy)
  2. G major, has the F# in the key signature
  3. blocked chords (3 notes at once)
  4. melodies + chords + accidentals (the hard one)

If you score 80% or more you can move to the next level. At the end it tells you
what level you got to.

Run it with:  streamlit run sightreading.py
"""
import streamlit as st
import matplotlib.pyplot as plt
import json
import io
import verovio
import numpy as np
import librosa
import streamlit.components.v1 as components
import music21
import difflib
import scipy
import scipy.optimize
import random
import time
st.set_page_config("Interactive sight reader app, test your prowess", page_icon="🎹")

import os

@st.cache_resource
def get_verovio_toolkit():
    tk = verovio.toolkit()
    # tell Verovio where its music fonts are so the sheet music draws right
    verovio_dir = os.path.dirname(verovio.__file__)
    data_path = os.path.join(verovio_dir, "data")
    if os.path.exists(data_path):
        tk.setResourcePath(data_path)
    return tk


def render_sheet_music(puzzle):
    """Turns the ABC music text into a picture of sheet music using Verovio."""
    tk = get_verovio_toolkit()
    tk.setOptions({"scale": 45, "adjustPageHeight": True, "pageWidth": 1000})
    tk.loadData(puzzle)
    return tk.renderToSVG(1)
def addlines(components):
    # just glues the lines of an ABC tune together so the exercises are easier to read below
    return "\n".join(components)


# settings on the side. you shouldn't really need to touch these unless the app
# keeps missing notes (move chord sensitivity down) or adds random notes (move it up)
with st.sidebar:
    hold_length = st.slider(
        label="How long to hold for", min_value=256, max_value=4096, step=256, value=1024
    )
    
    chord_threshold = st.slider(
        "Chord Sensitivity Threshold",
        min_value=0.10,
        max_value=0.60,
        value=0.25,
        step=0.05,
        help="Lower = picks up softer notes in chords; Higher = ignores background noise/overtones.",
    )    

# All the exercises. They're written in ABC notation which is a way to type music as text:
#   K:C = key of C,  M:4/4 = time signature,  L:1/4 = a plain letter is a quarter note
#   C D E = middle C, D, E     c d e = one octave higher     C, = one octave lower
#   ^ = sharp   _ = flat   = = natural   [CEG] = chord   C2 = twice as long   C/ = half as long
# IMPORTANT: always write the sharp/flat/natural on every note that needs it, because the
# answer key (music21) doesn't carry accidentals through the bar like a real musician would
LEVELS = {
    1: {
        "title": "Level 1: Basic C Major Traversal",
        "description": "Simple quarter, half, and eighth-note steps in C Major.",
        "exercises": [
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:C",
                "C E G2 | F/D/ A G C |]",
            ]),
            addlines([
                "X:1",
                "M:3/4",
                "L:1/4",
                "K:C",
                "G/F/ E/D/ C/A,/ | F/D/ C/E/ D/C/ |]",
            ]),
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:C",
                "E/F/ G E C | D/E/ F/D/ E2 | G/E/ C/D/ E D | C4 |]",
            ]),
            addlines([
                "X:1",
                "M:3/4",
                "L:1/4",
                "K:C",
                "C E G | A/G/ F E | D/E/ F D | C3 |]",
            ]),
        ],
    },
    2: {
        "title": "Level 2: G Major Scale Operations",
        "description": "Introduces F# in the key signature and eighth-note patterns.",
        "exercises": [
            addlines([
                "X:1",
                "M:6/8",
                "L:1/8",
                "K:G",
                "G B D g F E | D2 F E2 C | d2 f e2 c |]",
            ]),
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:G",
                "G B d B | g f d2 | c B A g |]",
            ]),
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:G",
                "D/G/ B/d/ c A | F/A/ d/c/ B G | E/G/ c/B/ A F | G4 |]",
            ]),
            addlines([
                "X:1",
                "M:6/8",
                "L:1/8",
                "K:G",
                "B2 d c2 A | F2 A G2 B | d2 f g2 d | B3 G3 |]",
            ]),
        ],
    },
    3: {
        "title": "Level 3: Basic Chords (Blocked)",
        "description": "Tests 3-note triads across octaves.",
        "exercises": [
            "X:1\nM:4/4\nL:1/4\nK:C\n[CEG]2 [EGc]2 | [EGc]2 [FAc]2 | [DFc]2 [CDF]2 | [CEG]4 | [ceg]4 |]",
            "X:1\nM:4/4\nL:1/4\nK:G\n[GBd]2 [Gce]2 | [ceg]2 [egc]2 | [Ace]2 [ceg]2 | [CEG]4 | [C,E,G,]4 |]",
            "X:1\nM:4/4\nL:1/4\nK:C\n[CEG]2 [FAc]2 | [GBd]2 [ceg]2 | [FAc]2 [GBd]2 | [CEG]4 |]",
            "X:1\nM:3/4\nL:1/4\nK:F\n[FAc]3 | [Bdf]3 | [ceg]3 | [FAc]3 | [fac']3 |]",
        ],
    },
    4: {
        "title": "Level 4: Melodies, Chords & Accidentals",
        "description": "Combines single-note lines, eighth-note chords, and chromatic accidentals.",
        "exercises": [
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:C",
                "C/B,/ A,/B,/ C A, | [E^GB]/ [E^GB]/ [E^GB]/ [E^GB]/ [^C^E^G]/ [^C^E^G]/ [^C^E^G]/ [^C^E^G]/ |]",
            ]),
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:F",
                "A F/G/ A d/B/ | [F_Ac]2 [B_df]2 | [EG=B]2 [EGc]2 |]",
            ]),
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:G",
                "G/^G/ A/^A/ B d | [D^FA]2 [G=Bd]2 | [^C=EG]2 [DFA]2 |]",
            ]),
            addlines([
                "X:1",
                "M:4/4",
                "L:1/4",
                "K:C",
                "E/_E/ D/_D/ C =E | [F_Ac]/ [F=Ac]/ [G=Bd]/ [GBd]/ [CEG]2 |]",
            ]),
        ],
    },
}


ATTEMPT_LIMIT = 60  # 60 seconds allowed for each attempt


@st.fragment(run_every=1)
def show_attempt_timer(start_time, limit_seconds):
    """Shows a live 60-second countdown bar while you record your attempt."""
    elapsed = time.time() - start_time
    remaining = max(0, int(limit_seconds - elapsed))
    progress = max(0.0, min(1.0, remaining / limit_seconds))
    if remaining == 0:
        st.error("Time's up! (60s limit reached) — click 'Restart 60s timer' to try again.")
    elif remaining <= 15:
        st.warning(f"⏱️ Time left: {remaining}s / {limit_seconds}s")
    else:
        st.info(f"⏱️ Time left: {remaining}s / {limit_seconds}s")
    st.progress(progress)


def format_event(event):
    """Makes notes readable, like [60, 64, 67] -> "C4+E4+G4"."""
    return "+".join(librosa.midi_to_note(m) for m in event)





def get_expected(puzzle):
    """The answer key: reads the exercise and lists the notes you're supposed to play, in order.
    Each item is a list of MIDI numbers (middle C = 60). A chord is just a list with 3 numbers."""
    score = music21.converter.parse(puzzle, format="abc")
    expected_midi = []
    for el in score.flatten().notes:
        if el.isNote:
            expected_midi.append([el.pitch.midi])
        elif el.isChord:
            expected_midi.append(sorted([n.pitch.midi for n in el]))
    return expected_midi


def extract_played_midi(audio, hold_length=1024, chord_threshold=0.25, expected_pitches=None):
    """The hard part: listens to your recording and figures out which notes you played.

    How it works (roughly):
      1. find every spot where a new key was hit (an "onset")
      2. look at the sound right after each hit and see which pitches are in it
      3. a piano note isn't just one pitch, it also rings at higher "overtones"
         (an octave up, an octave + a fifth up, etc). So if you play C4 the mic also hears
         some C5 and G5. We compare against patterns of what a real note sounds like so
         the overtones don't get counted as extra notes you didn't play
      4. ignore notes that are just still ringing from before

    expected_pitches = the notes in the exercise. Those get a little extra slack, because
    the top note of a chord is usually your pinky and it's quieter.
    
    """
    audio.seek(0)
    y, sr = librosa.load(io.BytesIO(audio.read()), sr=22050)
    y, _ = librosa.effects.trim(y, top_db=25)

    if len(y) == 0:
        return []

    # find where each key gets hit (higher delta/wait helps ignore clicks when letting go of keys)
    onset_frames = librosa.onset.onset_detect(
        y=y,
        sr=sr,
        backtrack=False,
        delta=0.14,
        wait=6,
    )
    onset_samples = librosa.frames_to_samples(onset_frames)

    # if fingers don't land at the exact same time on a chord, merge hits within 0.12 sec
    min_cord_gap = int(0.12 * sr)
    merged_onests = []
    for s in onset_samples:
        if not merged_onests or (s - merged_onests[-1]) >= min_cord_gap:
            merged_onests.append(int(s))

    # piano range starting at C2 (MIDI 36) and mapping sound frequencies to each piano key
    base_midi = 36
    n_notes = 60
    n_obs = 84
    n_fft = 16384
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    bin_ranges = []
    for k in range(n_obs):
        f_center = librosa.midi_to_hz(base_midi + k)
        i_lo = int(np.searchsorted(freqs, f_center * (2.0 ** (-0.35 / 12.0))))
        i_hi = int(np.searchsorted(freqs, f_center * (2.0 ** (0.35 / 12.0))))
        bin_ranges.append((i_lo, i_hi))

    # how loud each piano key's pitch is in a little slice of audio
    def fft_semitone_energy(seg):
        if len(seg) < 64:
            return np.zeros(n_obs)
        win = np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg * win, n=n_fft)) / (np.sum(win) + 1e-12)
        semi = np.zeros(n_obs)
        for k, (i_lo, i_hi) in enumerate(bin_ranges):
            if i_hi > i_lo:
                semi[k] = np.max(spec[i_lo:i_hi])
        return semi

    # sound patterns for a note + its overtones (+12, +19, +24 half steps) on different pianos/mics
    harm_offsets = [0, 12, 19, 24, 28, 31]
    profiles = [
        [1.0, 0.35, 0.18, 0.08, 0.04, 0.02],
        [1.0, 0.85, 0.60, 0.38, 0.25, 0.16],
        [0.75, 1.0, 0.78, 0.50, 0.34, 0.22],
        [0.40, 1.0, 0.80, 0.52, 0.35, 0.22],
        [0.45, 1.0, 0.35, 0.18, 0.10, 0.05],
    ]
    def note_activations(v, allowed):
        # match the sound against patterns for notes in allowed so overtones don't count as extra notes
        cols, owners = [], []
        for m in allowed:
            for profile in profiles:
                col = np.zeros(n_obs)
                for off, w in zip(harm_offsets, profile):
                    if m + off < n_obs:
                        col[m + off] = w
                cols.append(col / np.linalg.norm(col))
                owners.append(m)
        act = np.zeros(n_notes)
        if not cols:
            return act
        weights, _ = scipy.optimize.nnls(np.array(cols).T, v)
        for wt, m in zip(weights, owners):
            act[m] += wt
        return act

    evnts_data = []
    for i, start in enumerate(merged_onests):
        end = merged_onests[i + 1] if i + 1 < len(merged_onests) else len(y)
        if (end - start) < hold_length:
            continue

        ws = start + min(int(0.025 * sr), (end - start) // 5)
        we = min(end, ws + int(0.180 * sr))
        seg = y[ws:we] if (we - ws) >= 256 else y[start:end]
        post_v = fft_semitone_energy(seg)
        seg_rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0

        # onset_detect triggers a little late (about 0.05 sec after the key actually goes down),
        # so look 0.07 sec back to check what was ringing before this note
        pre_end = max(0, start - int(0.070 * sr))
        pre_start = max(0, pre_end - int(0.120 * sr))
        pre_v = fft_semitone_energy(y[pre_start:pre_end]) if (pre_end - pre_start) >= int(0.050 * sr) else np.zeros(n_obs)

        max_jump = float(np.max(np.maximum(0.0, post_v - pre_v)))
        evnts_data.append((post_v, pre_v, seg_rms, max_jump))

    if not evnts_data:
        return []

    max_rms = max(d[2] for d in evnts_data)
    global_max_jump = max(d[3] for d in evnts_data)
    if max_rms == 0 or global_max_jump == 0:
        return []

    detected_midi = []
    for post_v, pre_v, seg_rms, max_jump in evnts_data:
        # skip quiet clicks or echoes (high notes come through phone/laptop mics much
        # quieter than mid ones, so keep this loose)
        if seg_rms < 0.06 * max_rms or max_jump < 0.06 * global_max_jump:
            continue
        if np.max(post_v) == 0:
            continue
        v_norm = post_v / np.max(post_v)

        # notes that are in this exercise get a bit more slack: the top note of a chord
        # is often the soft pinky, and a note shared with the last chord was already ringing
        expected = set(expected_pitches or [])

        # a note has to actually show up on its own and get louder when the key is hit
        # (stops a fake note an octave lower from hiding the real chord notes,
        #  and ignores notes still ringing from the last chord)
        allowed = [
            m for m in range(n_notes)
            if v_norm[m] >= (0.04 if base_midi + m < 55 else 0.08)
            and post_v[m] >= (1.0 if base_midi + m in expected else 1.15) * pre_v[m]
        ]
        note_act = note_activations(v_norm, allowed)
        if np.max(note_act) == 0:
            continue
        act_norm = note_act / np.max(note_act)

        canidates = [
            (act_norm[m], m) for m in range(n_notes)
            if act_norm[m] >= (0.4 * chord_threshold if base_midi + m in expected else chord_threshold)
        ]

        # drop any leftover octave (+12) or fifth (+19) overtones
        canidates.sort(key=lambda x: x[1])
        kept = []
        for amp, m in canidates:
            is_ov = any(
                ((m - pm) == 12 and amp < 1.15 * pamp)
                or ((m - pm) in (19, 24) and amp < 0.85 * pamp)
                for pamp, pm in kept
            )
            if not is_ov:
                kept.append((amp, m))

        if len(kept) > 3:
            kept = sorted(kept, key=lambda x: x[0], reverse=True)[:3]

        if kept:
            detected_midi.append(sorted([base_midi + m for _, m in kept]))

    return detected_midi


def diagnose_performance(expected_midi, played_midi):
    """Compares what you were supposed to play with what you actually played.

    Uses difflib (like a spell checker for lists) to line the two up, so if you skip a note
    it doesn't mark everything after it wrong. Then it sorts mistakes into types:
    chord (missed a note in a chord), octave (right note, wrong C), accidentals (off by
    one half step, so probably forgot a sharp/flat).
    """
    exp_tuples = [tuple(e) for e in expected_midi]
    play_tuples = [tuple(p) for p in played_midi]

    matcher = difflib.SequenceMatcher(None, exp_tuples, play_tuples)
    accuracy = matcher.ratio() * 100
    hits = 0
    mistakes = []
    problems = {
        "octave": 0,
        "accidentals": 0,
        "chord": 0,
    }

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        exp_slice = exp_tuples[i1:i2]
        played_slice = play_tuples[j1:j2]

        if tag == "equal":
            hits += i2 - i1

        elif tag == "replace":
            for exp_ev, play_ev in zip(exp_slice, played_slice):
                exp_set = set(exp_ev)
                play_set = set(play_ev)

                if len(exp_set) > 1 and play_set.issubset(exp_set):
                    missing = sorted(exp_set - play_set)
                    missing_names = ", ".join(librosa.midi_to_note(m) for m in missing)
                    mistakes.append(
                        f"Missed **{missing_names}** in chord (played **{format_event(play_ev)}** instead of **{format_event(exp_ev)}**)"
                    )
                    problems["chord"] += 1

                elif len(exp_ev) == 1 and len(play_ev) == 1:
                    diff = abs(play_ev[0] - exp_ev[0])
                    if diff in (12, 24):
                        mistakes.append(
                            f"Wrong octave: played **{format_event(play_ev)}** instead of **{format_event(exp_ev)}**"
                        )
                        problems["octave"] += 1
                    elif diff == 1:
                        mistakes.append(
                            f"Missed accidental: played **{format_event(play_ev)}** instead of **{format_event(exp_ev)}**"
                        )
                        problems["accidentals"] += 1
                    else:
                        mistakes.append(
                            f"Played **{format_event(play_ev)}** instead of **{format_event(exp_ev)}**"
                        )

                else:
                    mistakes.append(
                        f"Played **{format_event(play_ev)}** instead of **{format_event(exp_ev)}**"
                    )

            if len(exp_slice) > len(played_slice):
                for leftover in exp_slice[len(played_slice):]:
                    mistakes.append(f"Did not play **{format_event(leftover)}**")
            elif len(played_slice) > len(exp_slice):
                for extra in played_slice[len(exp_slice):]:
                    mistakes.append(f"Played extra **{format_event(extra)}**")

        elif tag == "delete":
            exp_names = ", ".join(format_event(ev) for ev in exp_slice)
            mistakes.append(f"Did not play **{exp_names}**")

        elif tag == "insert":
            played_names = ", ".join(format_event(ev) for ev in played_slice)
            mistakes.append(f"Played extra **{played_names}**")

    return {
        "accuracy": round(accuracy, 1),
        "correct notes": hits,
        "total": len(exp_tuples),
        "mistakes": mistakes,
        "problems": problems,
    }


# Streamlit reruns the whole file every time you click something, so anything we need to
# remember (what level you're on, your scores) goes in session_state.
# It also picks a random exercise for each level so the test isn't the same every time.
if "diag_step" not in st.session_state:
    st.session_state.diag_step = 1
    st.session_state.diag_results = {}
    st.session_state.final_level = 0
    st.session_state.attempt_start = time.time()
    st.session_state.attempt_num = 1
    st.session_state.attempt_times = {}
    st.session_state.selected_exercises = {
        1: random.randint(0, 3),
        2: random.randint(0, 3),
        3: random.randint(0, 3),
        4: random.randint(0, 3),
    }

# safety defaults in case an older session is already open
if "attempt_start" not in st.session_state:
    st.session_state.attempt_start = time.time()
if "attempt_num" not in st.session_state:
    st.session_state.attempt_num = 1
if "attempt_times" not in st.session_state:
    st.session_state.attempt_times = {}

current_level = st.session_state.diag_step

if current_level <= len(LEVELS):
    exercise = LEVELS[current_level]["exercises"][st.session_state.selected_exercises[current_level]]
    st.header(f"For this exercise {LEVELS[current_level]['title']}")
    st.caption(LEVELS[current_level]["description"])

    # give the user a button to restart the 60-second timer for a fresh try
    timer_col, btn_col = st.columns([3, 1])
    with btn_col:
        if st.button("Restart 60s timer"):
            st.session_state.attempt_start = time.time()
            st.session_state.attempt_num += 1
            st.rerun()

    st.iframe(render_sheet_music(exercise), width=500, height=300, )
    audio_inp = st.audio_input(
        "Start recording here",
        key=f"recording_{current_level}_{st.session_state.attempt_num}",
    )

    if not audio_inp:
        with timer_col:
            show_attempt_timer(st.session_state.attempt_start, ATTEMPT_LIMIT)
        st.warning("No audio try again")
    else:
        # lock in how long this attempt took as soon as the recording finishes
        attempt_key = (current_level, st.session_state.attempt_num)
        if attempt_key not in st.session_state.attempt_times:
            st.session_state.attempt_times[attempt_key] = round(
                time.time() - st.session_state.attempt_start, 1
            )
        elapsed = st.session_state.attempt_times[attempt_key]
        timed_out = elapsed > ATTEMPT_LIMIT

        with timer_col:
            if timed_out:
                st.error(f"⏱️ Time's up! Took {elapsed}s (limit is {ATTEMPT_LIMIT}s). Click 'Restart 60s timer' to retry.")
            else:
                st.success(f"⏱️ Attempt finished in {elapsed}s / {ATTEMPT_LIMIT}s")

        expected_midi = get_expected(exercise)
        expected_pitches = {p for event in expected_midi for p in event}
        extracted = extract_played_midi(audio_inp, hold_length, chord_threshold, expected_pitches)
        scoredict = diagnose_performance(expected_midi, extracted)
        scoredict["elapsed"] = elapsed
        scoredict["timed_out"] = timed_out
        st.session_state.diag_results[current_level] = scoredict

        with st.expander("🔍 Debug: Expected vs. Detected Notes"):
            st.write(f"**Expected ({len(expected_midi)} events):** " + " | ".join(format_event(e) for e in expected_midi))
            st.write(f"**Detected ({len(extracted)} events):** " + " | ".join(format_event(e) for e in extracted))
            st.download_button(
                "Download this recording",
                data=audio_inp.getvalue(),
                file_name=f"level{current_level}_recording.wav",
                mime="audio/wav",
            )

        if scoredict["accuracy"] == 100 and not timed_out:
            st.success("great job, You aced it. Ready for next level!")
        elif scoredict["accuracy"] >= 80 and not timed_out:
            st.info(f"You are almost there, {scoredict['accuracy']} percent ")
        elif timed_out:
            st.warning(f"You got {scoredict['accuracy']}%, but went over the 60-second limit. Restart the timer to try again!")
        elif scoredict["accuracy"] >= 50:
            st.warning("You need to work on your sight reading for this level")
        else:
            st.warning("Less than half of your notes are correct get to work man!!")

        if len(scoredict["mistakes"]) >= 1:
            for n in scoredict["problems"].items():
                st.info(f"had {n[1]} {n[0]} errors")
            mistakes_joined = "\n".join(scoredict["mistakes"])
            st.info(f"Mistakes were: {mistakes_joined}")

        if scoredict["accuracy"] >= 80 and not timed_out:
            if st.button(label="advance to next level"):
                st.session_state.final_level = current_level
                st.session_state.diag_step += 1
                st.session_state.attempt_start = time.time()
                st.session_state.attempt_num = 1
                st.rerun()
        else:
            st.session_state.final_level = current_level - 1 if current_level > 1 else 0
            if timed_out:
                st.warning(f"Diagnostic test paused at level {current_level} because time ran out.")
            else:
                st.warning(f"Diagnostic test stopped at level {current_level}. ")
            if st.button("You have finished the test. Click here to view results"):
                st.session_state.diag_step = len(LEVELS) + 1
                st.rerun()
else:
    st.header(f"Diagnostic Test Complete! You got to level {st.session_state.final_level}")
    final = st.session_state.final_level

    if final == 4:
        st.info("You are on par with the greatest musicians for your sight reading test.")
    elif final == 3:
        st.info("You are at the level of an intermediate piano player!")
    elif final == 2:
        st.info("You are a late beginner now")
    elif final == 1:
        st.info("You need help")
    else:
        st.info("You did not pass Level 1 yet — start with basic C Major sight reading!")

    if st.button("Retake diagnostic"):
        st.session_state.diag_step = 1
        st.session_state.final_level = 0
        st.session_state.diag_results = {}
        st.session_state.attempt_start = time.time()
        st.session_state.attempt_num = 1
        st.session_state.attempt_times = {}
        st.session_state.selected_exercises = {
            1: random.randint(0, 3),
            2: random.randint(0, 3),
            3: random.randint(0, 3),
            4: random.randint(0, 3),
        }
        st.rerun()
    if st.button("view report"):
        for lvl,dict in st.session_state.diag_results.items():
            st.subheader(f"Level {lvl}")
            time_note = f" | Time: {dict['elapsed']}s / {ATTEMPT_LIMIT}s" if "elapsed" in dict else ""
            st.info(f"accuracy: {dict['accuracy']}{time_note}")
            st.write((addlines([f"Chords Missed: {dict['problems']['chord']}",f"Octaves missed: {dict['problems']['octave']}",f"Notes and Accidentals: {dict['problems']['accidentals']}"])))
        
