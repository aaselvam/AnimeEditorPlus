# Import music and clips

Keep source media and finished cuts in separate folders. The app never needs the files copied into a project folder.

## Folder layout

```
Documents/animeeditorplus_projects/
  _source/
    project2/
      Polaris (Instrumental).m4a
      sword_clips/
        clip-a.mp4
        clip-b.mov
  project2/
    POLARIS_SWORDS_1.mp4
  edits/
    edit_1.mp4
  _library/
  _work/
```

- `_source/<project>/` holds the song and the clip folder for that edit.
- `<project>/` holds only finished versioned cuts.
- `edits/` holds cuts made from the companion app.
- `_library/` caches converted clips, thumbnails, and action descriptions.
- `_work/` holds temporary render files. You can ignore it.

## Add a new edit

1. Create `_source/project3/`.
2. Put the song in that folder. MP3, WAV, or M4A all work.
3. Put every clip in `_source/project3/clips/`. MP4, MOV, MKV, WEBM, and AVI are accepted.
4. Start the companion with `Start AnimeEditorPlus.bat`.
5. Choose the song, then **Choose clip folder** and select `_source/project3/clips`.
6. If the clips are under 720p, turn on **Allow low-res clips**.
7. Build the timeline. The finished MP4 lands in `edits/`.

Clips stay where you put them. A `.mov` or odd frame rate is converted once into `_library/` and reused until the source file changes.

## Command-line build

```
python -B -S build_project.py project3 song.m4a clips --seconds 20 --low --name PROJECT3
```

This reads `_source/project3/song.m4a` and `_source/project3/clips/`, then writes `project3/PROJECT3_1.mp4`.

## What the library stores

Each clip gets a description of shot scale, camera angle, subject side, enter and exit direction, and camera move. The director uses that to continue action across cuts, for example carrying a left-to-right run through several clips and ending on an impact. Transitions and effects are chosen afterwards by the backend.
