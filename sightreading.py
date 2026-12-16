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
import random

st.set_page_config("Interactive sight reader app, test your prowess", page_icon="🎹")

import os

@st.cache_resource
def get_verovio_toolkit():
    tk = verovio.toolkit()
    # Explicitly point Verovio to its bundled Bravura/Leipzig font directory
    verovio_dir = os.path.dirname(verovio.__file__)
    data_path = os.path.join(verovio_dir, "data")
    if os.path.exists(data_path):
        tk.setResourcePath(data_path)
    return tk


def render_sheet_music(puzzle):
    tk = get_verovio_toolkit()
    tk.setOptions({"scale": 45, "adjustPageHeight": True, "pageWidth": 1000})
    tk.loadData(puzzle)
    return tk.renderToSVG(1)
def addlines(components):
    return "\n".join(components)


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
                "C/B,/ A,/B,/ C A, | [E^GB]/ [E^GB]/ [E^GB]/ [E^GB]/ [^CG^E]/ [^CG^E]/ [^CG^E]/ [^CG^E]/ |]",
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
                "E/_E/ D/_D/ C E | [F_Ac]/ [FAc]/ [G=Bd]/ [GBd]/ [CEG]2 |]",
            ]),
        ],
    },
}


def format_event(event):
    return "+".join(librosa.midi_to_note(m) for m in event)





def get_expected(puzzle):
    score = music21.converter.parse(puzzle, format="abc")
    expected_midi = []
    for el in score.flatten().notes:
        if el.isNote:
            expected_midi.append([el.pitch.midi])
        elif el.isChord:
            expected_midi.append(sorted([n.pitch.midi for n in el]))
    return expected_midi


def extract_played_midi(audio, hold_length=1024, chord_threshold=0.25):
    audio.seek(0)
    y, sr = librosa.load(io.BytesIO(audio.read()), sr=22050)
    y, _ = librosa.effects.trim(y, top_db=25)

    if len(y) == 0:
        return []

    # 1. Detect onsets on raw audio (keeps sharp hammer attack), without backtracking into previous chord
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=False, delta=0.05)
    onset_samples = librosa.frames_to_samples(onset_frames)

    # Merge micro-rolled chord strikes within 80ms into a single chord event
    min_chord_gap = int(0.08 * sr)
    merged_onsets = []
    for s in onset_samples:
        if not merged_onsets or (s - merged_onsets[-1]) >= min_chord_gap:
            merged_onsets.append(int(s))

    # 2. Separate harmonic content so percussive piano hammer thumps don't distort pitch
    y_harm = librosa.effects.harmonic(y, margin=3.0)

    fmin = librosa.note_to_hz("C2")
    base_midi = int(librosa.hz_to_midi(fmin))
    n_semi = 60
    bpo = 36  # 3 bins per semitone: sharp resolution for close chords like [C, D, F]

    score_harmonics = [(0, 1.0), (12, 0.55), (19, 0.35), (24, 0.25), (28, 0.15)]
    sub_harmonics = [(0, 1.0), (12, 0.95), (19, 0.75), (24, 0.55), (28, 0.40), (31, 0.30)]

    detected_midi = []

    for i in range(len(merged_onsets)):
        start = merged_onsets[i]
        end = merged_onsets[i + 1] if i + 1 < len(merged_onsets) else len(y_harm)
        if (end - start) < hold_length:
            continue

        # Skip initial ~35ms percussive hammer transient; use up to ~320ms steady harmonic sustain
        win_start = start + min(int(0.035 * sr), (end - start) // 4)
        win_end = min(end, win_start + int(0.320 * sr))
        segment = y_harm[win_start:win_end] if (win_end - win_start) >= 512 else y_harm[start:end]

        C = np.abs(
            librosa.cqt(segment, sr=sr, fmin=fmin, n_bins=n_semi * (bpo // 12), bins_per_octave=bpo)
        )
        spec36 = np.median(C, axis=1)

        # Collapse disjoint 3-bin windows ([-33¢, 0¢, +33¢]) into 60 semitone bins
        semi = np.array([
            np.max(spec36[max(0, 3 * k - 1): min(len(spec36), 3 * k + 2)])
            for k in range(n_semi)
        ])

        if np.max(semi) == 0:
            continue

        residual = semi / np.max(semi)
        notes_in_event = []

        # 3. Iterative harmonic-supported fundamental picking + overtone subtraction
        for _ in range(3):
            scores = np.zeros(n_semi)
            for m in range(n_semi):
                left = residual[m - 1] if m > 0 else 0.0
                right = residual[m + 1] if m < n_semi - 1 else 0.0
                if residual[m] < chord_threshold or residual[m] < left or residual[m] < right:
                    continue
                scores[m] = sum(
                    w * residual[m + off]
                    for off, w in score_harmonics
                    if m + off < n_semi
                )

            best = int(np.argmax(scores))
            if scores[best] <= 0:
                break

            # Bass mic roll-off guard: if the octave below has a real fundamental peak, pick the true fundamental
            if best >= 12 and residual[best - 12] >= max(0.18, 0.55 * chord_threshold):
                sub = best - 12
                sub_left = residual[sub - 1] if sub > 0 else 0.0
                sub_right = residual[sub + 1] if sub < n_semi - 1 else 0.0
                if residual[sub] >= sub_left and residual[sub] >= sub_right and (base_midi + sub) not in notes_in_event:
                    best = sub

            notes_in_event.append(base_midi + best)

            # Subtract this note and its harmonic overtone series (+12, +19, +24, +28, +31)
            ref_amp = residual[best]
            if best < 24 and best + 12 < n_semi:  # below C4, account for mic bass attenuation
                ref_amp = max(ref_amp, 0.9 * residual[best + 12])

            for off, w in sub_harmonics:
                idx = best + off
                if idx < n_semi:
                    residual[idx] = max(0.0, residual[idx] - w * ref_amp)
                    if off == 0:
                        if idx - 1 >= 0:
                            residual[idx - 1] = max(0.0, residual[idx - 1] - 0.5 * ref_amp)
                        if idx + 1 < n_semi:
                            residual[idx + 1] = max(0.0, residual[idx + 1] - 0.5 * ref_amp)

        if notes_in_event:
            detected_midi.append(sorted(notes_in_event))

    return detected_midi


def diagnose_performance(expected_midi, played_midi):
    """Aligns expected vs. played MIDI events and categorizes errors."""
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


if "diag_step" not in st.session_state:
    st.session_state.diag_step = 1
    st.session_state.diag_results = {}
    st.session_state.final_level = 0
    st.session_state.selected_exercises = {
        1: random.randint(0, 3),
        2: random.randint(0, 3),
        3: random.randint(0, 3),
        4: random.randint(0, 3),
    }

current_level = st.session_state.diag_step

if current_level <= len(LEVELS):
    exercise = LEVELS[current_level]["exercises"][st.session_state.selected_exercises[current_level]]
    st.header(f"For this exercise {LEVELS[current_level]['title']}")
    st.caption(LEVELS[current_level]["description"])
    st.iframe(render_sheet_music(exercise), width=500, height=300, )
    audio_inp = st.audio_input("Start recording here", key=f"recording_{current_level}")

    if not audio_inp:
        st.warning("No audio try again")
    else:
        extracted = extract_played_midi(audio_inp, hold_length, chord_threshold)
        expected_midi = get_expected(exercise)
        scoredict = diagnose_performance(expected_midi, extracted)
        st.session_state.diag_results[current_level] = scoredict

        if scoredict["accuracy"] == 100:
            st.success("great job, You aced it. Ready for next level!")
        elif scoredict["accuracy"] >= 80:
            st.info(f"You are almost there, {scoredict['accuracy']} percent ")
        elif scoredict["accuracy"] >= 50:
            st.warning("You need to work on your sight reading for this level")
        else:
            st.warning("Less than half of your notes are correct get to work man!!")

        if len(scoredict["mistakes"]) >= 1:
            for n in scoredict["problems"].items():
                st.info(f"had {n[1]} {n[0]} errors")
            mistakes_joined = "\n".join(scoredict["mistakes"])
            st.info(f"Mistakes were: {mistakes_joined}")

        if scoredict["accuracy"] >= 80:
            if st.button(label="advance to next level"):
                st.session_state.final_level = current_level
                st.session_state.diag_step += 1
                st.rerun()
        else:
            st.session_state.final_level = current_level - 1 if current_level > 1 else 0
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
            st.info(f"accuracy: {dict['accuracy']}")
            st.write((addlines([f"Chords Missed: {dict['problems']['chord']}",f"Octaves missed: {dict['problems']['octave']}",f"Notes and Accidentals: {dict['problems']['accidentals']}"])))
        
