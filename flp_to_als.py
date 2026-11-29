#!/usr/bin/env python3
"""Convert an FL Studio project (.flp) into an Ableton Live set (.als).

What comes across:
  * tempo and time signature
  * one MIDI track per FL channel that has notes in a placed pattern, with a
    MIDI clip wherever the pattern sits in the FL playlist
  * one audio track per FL playlist track holding audio clips, with clips
    pointing at the same sample files (found next to the .flp, or in --samples)
  * overlapping clips on one FL track are spread over extra Live tracks,
    because Live can't overlap clips on a single track

What doesn't (it is listed at the end of each run):
  * instruments and effects (FL plugins, VSTs): load them in Live yourself
  * mixer routing, sends, volume/pan, channel sampler settings
  * automation clips

Requirements: PyFLP (pip install pyflp). PyFLP 2.2 fails on Python 3.11+,
so run this with Python 3.10 or older, e.g.:
    python3.10 -m venv ~/.venvs/flp && ~/.venvs/flp/bin/pip install pyflp
    ~/.venvs/flp/bin/python flp_to_als.py song.flp

The set is built from a template saved by your own Live version (by default
the DefaultLiveSet.als inside the Live 12 app), so the XML matches your Live.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import math
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

DEFAULT_TEMPLATE = (
    "/Applications/Ableton Live 12 Suite.app/Contents/App-Resources/"
    "Builtin/Templates/DefaultLiveSet.als"
)

# --------------------------------------------------------------------------
# Reading the FL project
# --------------------------------------------------------------------------


@dataclass
class Note:
    start: float  # beats, relative to clip content start
    length: float
    key: int  # MIDI note number (FL's C5 == 60 == Live's C3)
    velocity: int


@dataclass
class MidiClipSpec:
    start: float  # beats in the arrangement
    length: float
    offset: float  # beats into the pattern where the clip starts
    name: str
    notes: list[Note]


@dataclass
class AudioClipSpec:
    start: float
    length: float  # beats
    offset_s: float  # seconds into the sample
    name: str
    sample: Path


@dataclass
class LiveTrackSpec:
    kind: str  # "midi" or "audio"
    name: str
    clips: list = field(default_factory=list)


def _g(obj, attr, default=None):
    """getattr that also swallows PyFLP's KeyError for missing events."""
    try:
        return getattr(obj, attr)
    except (AttributeError, KeyError, ValueError):
        return default


def _valid(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def resolve_sample(raw: str | None, search_dirs: list[Path]) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    name = PureWindowsPath(raw).name  # FL paths are usually Windows-style
    for d in search_dirs:
        cand = d / name
        if cand.is_file():
            return cand
    for d in search_dirs:  # last resort: recursive search
        for cand in d.rglob(name):
            if cand.is_file():
                return cand
    return None


def read_flp(flp_path: Path, search_dirs: list[Path], report: list[str]):
    import pyflp
    from pyflp.channel import Automation, Instrument, Sampler

    proj = pyflp.parse(str(flp_path))
    ppq = proj.ppq
    tempo = float(proj.tempo)
    ts = _g(proj.arrangements, "time_signature")
    num = _g(ts, "num", 4) or 4
    den = _g(ts, "beat", 4) or 4

    channels = {ch.iid: ch for ch in proj.channels}
    patterns = {pat.iid: pat for pat in proj.patterns}

    def ch_name(ch):
        name = _g(ch, "name")
        if name:
            return name
        if isinstance(ch, Sampler) and _g(ch, "sample_path"):
            return Path(PureWindowsPath(str(ch.sample_path)).name).stem
        return f"Channel {ch.iid + 1}"

    arrangements = list(proj.arrangements)
    if len(arrangements) > 1:
        report.append(f"{len(arrangements)} arrangements found; only the first was converted.")
    arr = arrangements[0]

    midi_tracks: dict[int, LiveTrackSpec] = {}  # FL channel iid -> track
    audio_tracks: list[LiveTrackSpec] = []
    used_channels: set[int] = set()
    missing_samples: set[str] = set()
    automation_items = 0

    for fl_track in arr.tracks:
        items = list(fl_track)
        if not items:
            continue
        track_name = _g(fl_track, "name")
        audio_spec = None
        for it in items:
            if _g(it, "muted"):
                report.append(f"Muted playlist item at beat {it.position / ppq:g} skipped.")
                continue
            pos = it.position / ppq
            length = it.length / ppq
            offsets = _g(it, "offsets", (None, None)) or (None, None)
            start_off = offsets[0] if offsets else None

            pat = _g(it, "pattern")
            if pat is not None:  # pattern clip -> MIDI clip per channel
                off_beats = start_off / ppq if _valid(start_off) and start_off > 0 else 0.0
                by_channel: dict[int, list[Note]] = {}
                for n in pat.notes:
                    by_channel.setdefault(n.rack_channel, []).append(
                        Note(n.position / ppq, n.length / ppq, int(n["key"]), int(n.velocity))
                    )
                pname = _g(pat, "name") or f"Pattern {pat.iid}"
                for ch_iid, notes in sorted(by_channel.items()):
                    ch = channels.get(ch_iid)
                    used_channels.add(ch_iid)
                    if ch_iid not in midi_tracks:
                        midi_tracks[ch_iid] = LiveTrackSpec(
                            "midi", ch_name(ch) if ch else f"Channel {ch_iid + 1}"
                        )
                    midi_tracks[ch_iid].clips.append(
                        MidiClipSpec(pos, length, off_beats, pname, notes)
                    )
                continue

            ch = _g(it, "channel")
            if ch is None:
                report.append(f"Playlist item at beat {pos:g} has no pattern or channel; skipped.")
                continue
            used_channels.add(ch.iid)
            if isinstance(ch, Automation):
                automation_items += 1
                continue
            if not isinstance(ch, Sampler):
                report.append(f"Playlist item for '{ch_name(ch)}' isn't audio; skipped.")
                continue
            raw = str(_g(ch, "sample_path") or "")
            sample = resolve_sample(raw, search_dirs)
            if sample is None:
                missing_samples.add(raw or ch_name(ch))
                continue
            # FL audio clip offsets look like milliseconds; -1 / nan mean "none".
            off_s = start_off / 1000.0 if _valid(start_off) and start_off > 0 else 0.0
            if audio_spec is None:
                audio_spec = LiveTrackSpec("audio", track_name or ch_name(ch))
                audio_tracks.append(audio_spec)
            audio_spec.clips.append(AudioClipSpec(pos, length, off_s, ch_name(ch), sample))

    for raw in sorted(missing_samples):
        report.append(f"Sample not found, its clips were skipped: {raw}")
    if automation_items:
        report.append(f"{automation_items} automation clip(s) skipped (automation isn't converted).")

    for iid, ch in channels.items():
        if isinstance(ch, Instrument) and iid in used_channels:
            plugin = _g(ch, "internal_name") or "plugin"
            if plugin == "Fruity Wrapper":
                plugin = "VST plugin"
            report.append(f"'{ch_name(ch)}' used {plugin}: load an instrument on its Live track.")
    unused = [ch_name(ch) for iid, ch in channels.items() if iid not in used_channels]
    if unused:
        report.append("Channels with nothing in the playlist (not converted): " + ", ".join(unused))

    summary = {
        "fl_version": str(proj.version),
        "tempo": tempo,
        "time_signature": (num, den),
        "channels": len(channels),
        "patterns": {iid: len(list(p.notes)) for iid, p in patterns.items()},
    }
    tracks = list(midi_tracks.values()) + audio_tracks
    return summary, tracks


# --------------------------------------------------------------------------
# Live set building
# --------------------------------------------------------------------------


def split_overlaps(track: LiveTrackSpec) -> list[LiveTrackSpec]:
    """Spread clips over as many tracks as needed so none overlap."""
    lanes: list[LiveTrackSpec] = []
    ends: list[float] = []
    for clip in sorted(track.clips, key=lambda c: c.start):
        for i, end in enumerate(ends):
            if clip.start >= end - 1e-9:
                lanes[i].clips.append(clip)
                ends[i] = clip.start + clip.length
                break
        else:
            lanes.append(LiveTrackSpec(track.kind, track.name, [clip]))
            ends.append(clip.start + clip.length)
    return lanes


def wav_info(path: Path) -> tuple[int, int]:
    """Return (frames, sample_rate) from a WAV/AIFF header."""
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE":
            rate = channels = bits = None
            block = None
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
                if cid == b"fmt ":
                    fmt = f.read(size)
                    channels, rate = struct.unpack("<HI", fmt[2:8])
                    block = struct.unpack("<H", fmt[12:14])[0]
                    bits = struct.unpack("<H", fmt[14:16])[0]
                    if size % 2:
                        f.read(1)
                elif cid == b"data":
                    if rate and block:
                        return size // block, rate
                    break
                else:
                    f.seek(size + (size % 2), 1)
        elif head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid, size = hdr[:4], struct.unpack(">I", hdr[4:])[0]
                if cid == b"COMM":
                    data = f.read(size)
                    frames = struct.unpack(">I", data[2:6])[0]
                    exp, mant = struct.unpack(">HQ", data[8:18])
                    rate = int(mant * 2.0 ** ((exp & 0x7FFF) - 16383 - 63))
                    return frames, rate
                f.seek(size + (size % 2), 1)
    raise ValueError(f"Can't read audio header of {path}")


MIDI_CLIP_XML = """<MidiClip Id="0" Time="0">
<LomId Value="0" /><LomIdView Value="0" />
<CurrentStart Value="0" /><CurrentEnd Value="4" />
<Loop><LoopStart Value="0" /><LoopEnd Value="4" /><StartRelative Value="0" /><LoopOn Value="false" />
<OutMarker Value="4" /><HiddenLoopStart Value="0" /><HiddenLoopEnd Value="4" /></Loop>
<Name Value="" /><Annotation Value="" /><Color Value="0" />
<LaunchMode Value="0" /><LaunchQuantisation Value="0" />
<TimeSignature><TimeSignatures><RemoteableTimeSignature Id="0"><Numerator Value="4" /><Denominator Value="4" /><Time Value="0" /></RemoteableTimeSignature></TimeSignatures></TimeSignature>
<Envelopes><Envelopes /></Envelopes>
<ScrollerTimePreserver><LeftTime Value="0" /><RightTime Value="4" /></ScrollerTimePreserver>
<TimeSelection><AnchorTime Value="0" /><OtherTime Value="0" /></TimeSelection>
<Legato Value="false" /><Ram Value="false" />
<GrooveSettings><GrooveId Value="-1" /></GrooveSettings>
<Disabled Value="false" /><VelocityAmount Value="0" />
<FollowAction><FollowTime Value="4" /><IsLinked Value="true" /><LoopIterations Value="1" /><FollowActionA Value="4" /><FollowActionB Value="0" /><FollowChanceA Value="100" /><FollowChanceB Value="0" /><JumpIndexA Value="1" /><JumpIndexB Value="1" /><FollowActionEnabled Value="false" /></FollowAction>
<Grid><FixedNumerator Value="1" /><FixedDenominator Value="16" /><GridIntervalPixel Value="20" /><Ntoles Value="2" /><SnapToGrid Value="true" /><Fixed Value="false" /></Grid>
<FreezeStart Value="0" /><FreezeEnd Value="0" /><IsWarped Value="true" /><TakeId Value="1" />
<Notes><KeyTracks /><PerNoteEventStore><EventLists /></PerNoteEventStore><NoteProbabilityGroups />
<ProbabilityGroupIdGenerator><NextId Value="1" /></ProbabilityGroupIdGenerator><NoteIdGenerator><NextId Value="1" /></NoteIdGenerator></Notes>
<BankSelectCoarse Value="-1" /><BankSelectFine Value="-1" /><ProgramChange Value="-1" />
<NoteEditorFoldInZoom Value="-1" /><NoteEditorFoldInScroll Value="0" /><NoteEditorFoldOutZoom Value="-1" /><NoteEditorFoldOutScroll Value="0" />
<NoteEditorFoldScaleZoom Value="-1" /><NoteEditorFoldScaleScroll Value="0" />
<ScaleInformation><RootNote Value="0" /><Name Value="Major" /></ScaleInformation>
<IsInKey Value="false" /><NoteSpellingPreference Value="0" /><AccidentalSpellingPreference Value="3" /><PreferFlatRootNote Value="false" />
<ExpressionGrid><FixedNumerator Value="1" /><FixedDenominator Value="16" /><GridIntervalPixel Value="20" /><Ntoles Value="2" /><SnapToGrid Value="false" /><Fixed Value="false" /></ExpressionGrid>
</MidiClip>"""

AUDIO_CLIP_XML = """<AudioClip Id="0" Time="0">
<LomId Value="0" /><LomIdView Value="0" />
<CurrentStart Value="0" /><CurrentEnd Value="1" />
<Loop><LoopStart Value="0" /><LoopEnd Value="1" /><StartRelative Value="0" /><LoopOn Value="false" />
<OutMarker Value="1" /><HiddenLoopStart Value="0" /><HiddenLoopEnd Value="1" /></Loop>
<Name Value="" /><Annotation Value="" /><Color Value="0" />
<LaunchMode Value="0" /><LaunchQuantisation Value="0" />
<TimeSignature><TimeSignatures><RemoteableTimeSignature Id="0"><Numerator Value="4" /><Denominator Value="4" /><Time Value="0" /></RemoteableTimeSignature></TimeSignatures></TimeSignature>
<Envelopes><Envelopes /></Envelopes>
<ScrollerTimePreserver><LeftTime Value="0" /><RightTime Value="1" /></ScrollerTimePreserver>
<TimeSelection><AnchorTime Value="0" /><OtherTime Value="0" /></TimeSelection>
<Legato Value="false" /><Ram Value="false" />
<GrooveSettings><GrooveId Value="-1" /></GrooveSettings>
<Disabled Value="false" /><VelocityAmount Value="0" />
<FollowAction><FollowTime Value="4" /><IsLinked Value="true" /><LoopIterations Value="1" /><FollowActionA Value="4" /><FollowActionB Value="0" /><FollowChanceA Value="100" /><FollowChanceB Value="0" /><JumpIndexA Value="1" /><JumpIndexB Value="1" /><FollowActionEnabled Value="false" /></FollowAction>
<Grid><FixedNumerator Value="1" /><FixedDenominator Value="16" /><GridIntervalPixel Value="20" /><Ntoles Value="2" /><SnapToGrid Value="true" /><Fixed Value="false" /></Grid>
<FreezeStart Value="0" /><FreezeEnd Value="0" /><IsWarped Value="false" /><TakeId Value="1" />
<SampleRef>
<FileRef><RelativePathType Value="1" /><RelativePath Value="" /><Path Value="" /><Type Value="2" /><LivePackName Value="" /><LivePackId Value="" /><OriginalFileSize Value="0" /><OriginalCrc Value="0" /></FileRef>
<LastModDate Value="0" /><SourceContext /><SampleUsageHint Value="0" /><DefaultDuration Value="0" /><DefaultSampleRate Value="44100" />
</SampleRef>
<Onsets><UserOnsets /><HasUserOnsets Value="false" /></Onsets>
<WarpMode Value="0" /><GranularityTones Value="30" /><GranularityTexture Value="65" /><FluctuationTexture Value="25" />
<TransientResolution Value="6" /><TransientLoopMode Value="2" /><TransientEnvelope Value="100" />
<ComplexProFormants Value="100" /><ComplexProEnvelope Value="128" />
<Sync Value="true" /><HiQ Value="true" /><Fade Value="true" />
<Fades><FadeInLength Value="0" /><FadeOutLength Value="0" /><ClipFadesAreInitialized Value="true" /><CrossfadeInState Value="0" />
<FadeInCurveSkew Value="0" /><FadeInCurveSlope Value="0" /><FadeOutCurveSkew Value="0" /><FadeOutCurveSlope Value="0" />
<IsDefaultFadeIn Value="true" /><IsDefaultFadeOut Value="true" /></Fades>
<PitchCoarse Value="0" /><PitchFine Value="0" /><SampleVolume Value="1" />
<WarpMarkers><WarpMarker Id="0" SecTime="0" BeatTime="0" /><WarpMarker Id="1" SecTime="1" BeatTime="1" /></WarpMarkers>
<SavedWarpMarkersForStretched /><MarkersGenerated Value="false" /><IsSongTempoLeader Value="false" />
</AudioClip>"""


def _set(el: ET.Element, path: str, value) -> None:
    node = el.find(path)
    if node is None:
        raise KeyError(f"{el.tag} has no {path}")
    node.set("Value", _fmt(value) if not isinstance(value, str) else value)


def _fmt(x) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float):
        return f"{x:.12g}"
    return str(x)


def _set_times(clip: ET.Element, start: float, end: float, loop_start: float, loop_end: float):
    clip.set("Time", _fmt(start))
    _set(clip, "CurrentStart", start)
    _set(clip, "CurrentEnd", end)
    _set(clip, "Loop/LoopStart", loop_start)
    _set(clip, "Loop/LoopEnd", loop_end)
    _set(clip, "Loop/OutMarker", loop_end)
    _set(clip, "Loop/HiddenLoopStart", loop_start)
    _set(clip, "Loop/HiddenLoopEnd", loop_end)
    _set(clip, "ScrollerTimePreserver/LeftTime", loop_start)
    _set(clip, "ScrollerTimePreserver/RightTime", loop_end)


def make_midi_clip(spec: MidiClipSpec, clip_id: int, color: int, ts) -> ET.Element:
    clip = ET.fromstring(MIDI_CLIP_XML)
    clip.set("Id", str(clip_id))
    start, end = spec.start, spec.start + spec.length
    lo, hi = spec.offset, spec.offset + spec.length
    _set_times(clip, start, end, lo, hi)
    _set(clip, "Name", spec.name)
    _set(clip, "Color", color)
    _set(clip, "TimeSignature/TimeSignatures/RemoteableTimeSignature/Numerator", ts[0])
    _set(clip, "TimeSignature/TimeSignatures/RemoteableTimeSignature/Denominator", ts[1])
    keytracks = clip.find("Notes/KeyTracks")
    note_id = 1
    by_key: dict[int, list[Note]] = {}
    for n in spec.notes:
        if n.start >= hi or n.start + n.length <= lo:
            continue  # outside the part of the pattern this clip shows
        by_key.setdefault(n.key, []).append(n)
    for kt_id, key in enumerate(sorted(by_key)):
        kt = ET.SubElement(keytracks, "KeyTrack", Id=str(kt_id))
        notes_el = ET.SubElement(kt, "Notes")
        for n in sorted(by_key[key], key=lambda n: n.start):
            ET.SubElement(
                notes_el, "MidiNoteEvent",
                Time=_fmt(n.start), Duration=_fmt(n.length),
                Velocity=_fmt(max(1, min(127, n.velocity))), VelocityDeviation="0",
                OffVelocity="64", Probability="1", IsEnabled="true", NoteId=str(note_id),
            )
            note_id += 1
        ET.SubElement(kt, "MidiKey", Value=str(key))
    _set(clip, "Notes/NoteIdGenerator/NextId", note_id)
    return clip


_info_cache: dict[Path, tuple[int, int]] = {}


def make_audio_clip(spec: AudioClipSpec, clip_id: int, color: int, ts, tempo: float,
                    set_dir: Path) -> ET.Element:
    clip = ET.fromstring(AUDIO_CLIP_XML)
    clip.set("Id", str(clip_id))
    if spec.sample not in _info_cache:
        _info_cache[spec.sample] = wav_info(spec.sample)
    frames, rate = _info_cache[spec.sample]
    dur_s = frames / rate
    # Unwarped clip: arrangement times in beats, loop region in sample seconds.
    want_s = spec.length * 60.0 / tempo
    lo = min(spec.offset_s, dur_s)
    hi = min(lo + want_s, dur_s)
    length_beats = (hi - lo) * tempo / 60.0
    _set_times(clip, spec.start, spec.start + length_beats, lo, hi)
    _set(clip, "Name", spec.name)
    _set(clip, "Color", color)
    _set(clip, "TimeSignature/TimeSignatures/RemoteableTimeSignature/Numerator", ts[0])
    _set(clip, "TimeSignature/TimeSignatures/RemoteableTimeSignature/Denominator", ts[1])
    absolute = spec.sample.resolve()
    _set(clip, "SampleRef/FileRef/RelativePath", os.path.relpath(absolute, set_dir.resolve()))
    _set(clip, "SampleRef/FileRef/Path", str(absolute))
    _set(clip, "SampleRef/FileRef/OriginalFileSize", absolute.stat().st_size)
    _set(clip, "SampleRef/LastModDate", int(absolute.stat().st_mtime))
    _set(clip, "SampleRef/DefaultDuration", frames)
    _set(clip, "SampleRef/DefaultSampleRate", rate)
    markers = clip.findall("WarpMarkers/WarpMarker")
    markers[1].set("SecTime", _fmt(dur_s))
    markers[1].set("BeatTime", _fmt(dur_s * tempo / 60.0))
    return clip


class IdAllocator:
    """Gives every cloned track fresh global ids so nothing collides."""

    # Everything Live keeps in its "pointee" id namespace: automation and
    # modulation targets, Pointee, and the per-track MIDI ControllerTargets.N.
    GLOBAL = re.compile(r"(Target$|^Pointee$|^ControllerTargets\.\d+$)")

    def __init__(self, root: ET.Element):
        ids = [int(e.get("Id")) for e in root.iter() if e.get("Id", "").isdigit()]
        npi = root.find("LiveSet/NextPointeeId")
        self.next = max(max(ids, default=0), int(npi.get("Value")) if npi is not None else 0) + 1

    def take(self) -> int:
        self.next += 1
        return self.next - 1

    def renumber(self, el: ET.Element) -> None:
        for e in el.iter():
            if "Id" in e.attrib and self.GLOBAL.search(e.tag):
                e.set("Id", str(self.take()))


def build_set(template: Path, out: Path, summary: dict, tracks: list[LiveTrackSpec],
              report: list[str]) -> int:
    with gzip.open(template, "rb") as f:
        tree = ET.parse(f)
    root = tree.getroot()
    ls = root.find("LiveSet")
    tracks_el = ls.find("Tracks")
    proto = {
        "midi": tracks_el.find("MidiTrack"),
        "audio": tracks_el.find("AudioTrack"),
    }
    if proto["midi"] is None or proto["audio"] is None:
        sys.exit("Template needs at least one MIDI and one audio track.")
    proto = {k: copy.deepcopy(v) for k, v in proto.items()}
    for t in list(tracks_el):
        if t.tag in ("MidiTrack", "AudioTrack", "GroupTrack"):
            tracks_el.remove(t)
    returns = [t for t in list(tracks_el)]
    for t in returns:
        tracks_el.remove(t)

    ids = IdAllocator(root)
    tempo = summary["tempo"]
    ts = summary["time_signature"]

    # Tempo and time signature (manual value plus any automation events).
    mixer = ls.find("MainTrack/DeviceChain/Mixer")
    _set(mixer, "Tempo/Manual", tempo)
    den_index = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}.get(ts[1], 2)
    _set(mixer, "TimeSignature/Manual", den_index * 99 + ts[0] - 1)
    tempo_target = mixer.find("Tempo/AutomationTarget").get("Id")
    sig_target = mixer.find("TimeSignature/AutomationTarget").get("Id")
    for env in ls.iter("AutomationEnvelope"):
        pid = env.find("EnvelopeTarget/PointeeId")
        if pid is None:
            continue
        for ev in env.iter("FloatEvent"):
            if pid.get("Value") == tempo_target:
                ev.set("Value", _fmt(tempo))
        for ev in env.iter("EnumEvent"):
            if pid.get("Value") == sig_target:
                ev.set("Value", str(den_index * 99 + ts[0] - 1))

    set_dir = out.parent
    clip_id = 0
    song_end = 0.0
    n_tracks = 0
    lanes = []
    for color_i, spec in enumerate(tracks):
        for lane in split_overlaps(spec):
            lanes.append(((color_i * 7 + 2) % 70, lane))
    seen: dict[str, int] = {}
    for _, lane in lanes:  # Live allows duplicate names, but they confuse
        base = lane.name
        seen[base] = seen.get(base, 0) + 1
        lane.name = base if seen[base] == 1 else f"{base} ({seen[base]})"
    for color, lane in lanes:
        el = copy.deepcopy(proto[lane.kind])
        ids.renumber(el)
        el.set("Id", str(ids.take()))
        _set(el, "Name/EffectiveName", lane.name)
        _set(el, "Name/UserName", lane.name)
        _set(el, "Color", color)
        if lane.kind == "midi":
            events = el.find("DeviceChain/MainSequencer/ClipTimeable/ArrangerAutomation/Events")
        else:
            events = el.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
        for c in lane.clips:
            if lane.kind == "midi":
                clip = make_midi_clip(c, clip_id, color, ts)
            else:
                clip = make_audio_clip(c, clip_id, color, ts, tempo, set_dir)
            events.append(clip)
            clip_id += 1
            song_end = max(song_end, float(clip.find("CurrentEnd").get("Value")))
        tracks_el.append(el)
        n_tracks += 1
    for t in returns:
        tracks_el.append(t)

    ls.find("NextPointeeId").set("Value", str(ids.next))
    transport = ls.find("Transport")
    if transport is not None and song_end > 0:
        _set(transport, "LoopStart", 0)
        _set(transport, "LoopLength", math.ceil(song_end / ts[0]) * ts[0])

    ET.indent(tree, "\t")
    data = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")
    with gzip.open(out, "wb") as f:
        f.write(data)
    report.insert(0, f"Wrote {n_tracks} tracks and {clip_id} clips to {out}")
    return n_tracks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("flp", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="output .als (default: next to the .flp)")
    ap.add_argument("--template", type=Path, default=Path(DEFAULT_TEMPLATE),
                    help="empty Live set saved by your Live version")
    ap.add_argument("--samples", type=Path, action="append", default=[],
                    help="extra folder to look for samples in (repeatable)")
    ap.add_argument("--summary-only", action="store_true",
                    help="print what was found in the .flp and stop")
    args = ap.parse_args()

    flp = args.flp.expanduser()
    out = (args.out or flp.with_suffix(".als")).expanduser()
    search = [flp.parent] + [p.expanduser() for p in args.samples]
    report: list[str] = []
    summary, tracks = read_flp(flp, search, report)

    print(f"FL Studio {summary['fl_version']}, {summary['tempo']:g} BPM, "
          f"{summary['time_signature'][0]}/{summary['time_signature'][1]}, "
          f"{summary['channels']} channels")
    print("Patterns (notes):", ", ".join(f"{k}: {v}" for k, v in summary["patterns"].items()))
    for t in tracks:
        print(f"  {t.kind:5} {t.name!r}: {len(t.clips)} clips")
    if args.summary_only:
        return

    if not args.template.is_file():
        sys.exit(f"Template not found: {args.template} (pass --template)")
    if out.exists():
        sys.exit(f"{out} already exists; pass -o to choose another name.")
    build_set(args.template, out, summary, tracks, report)
    print()
    for line in report:
        print("- " + line)


if __name__ == "__main__":
    main()
