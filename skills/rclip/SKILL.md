---
name: rclip
description: Find images on the user's computer, external drive, or NAS by what they show, using a text description, an example image, or both, with the rclip CLI. Use when the user asks to find photos, screenshots, or other images by their content, e.g. "find my photos of the beach", "which screenshots show an error dialog", or "find pictures similar to this one".
---

# rclip

rclip ranks the images in the current directory and its subdirectories by how well they match a query. It runs a CLIP model locally, so no image leaves the machine.

## Install

Check with `rclip --version`: this skill needs rclip 5 or later. If it's missing or older, ask the user before installing it, then use the command for their system from https://github.com/yurijmikhalevich/rclip#installation.

## Search

Run rclip from the narrowest folder that holds the images, in a subshell so the working directory doesn't change:

```bash
(cd ~/Pictures/2024 && rclip --json -t 20 "a dog running on the beach")
```

- stdout is a JSON array ordered from the best match: `[{"score": 0.297, "filepath": "/Users/me/Pictures/2024/IMG_0412.jpg"}, ...]`. Progress, warnings, and errors go to stderr.
- `-t N` sets how many results to return. Default: 10.
- Every run checks the folder for added, changed, or removed images. After one run has checked it, pass `-n` to the queries that follow, including parallel ones, to skip the check. Drop `-n` again once images may have changed, e.g. after you or the user add, move, or edit images, or when you come back to the folder later.
- Exit codes: `0` success, `2` invalid arguments, `1` other errors.
- Scores only rank the results of one query; they aren't probabilities, so don't filter by a fixed threshold or compare scores across queries.
- Write the query in English as a description of what the image shows, e.g. `"a red car parked in snow"`, not as an instruction like `"find red cars"`.
- rclip returns results even when nothing matches. If you can view images, open the top results to confirm they match before reporting them, and don't trust lower-ranked results without checking; if you can't, present them as the closest matches, not as confirmed ones.

## Query syntax

- An image path or URL as the query finds similar images. A relative path must start with `./`: `rclip --json ./cat.jpg`.
- Add or subtract queries: `rclip --json "./beach.jpg" + sunset - people`. Quote each term that has spaces.
- Weight any query with a multiplier prefix, e.g. `"2:golden retriever"`. Image queries usually outweigh text ones, so raise the text weight when combining them.

## Indexing

- The first run downloads the model once, which needs internet access, and indexes every image under the current directory. Speed depends on the hardware: an Apple M1 Max indexes about 50,000 images in 7 minutes, and low-power CPUs, like a NAS's, are much slower. If indexing will likely take more than a few minutes, tell the user, and consider running `rclip --index-only` there in the background, so a command timeout doesn't interrupt it, and wait for it to finish before searching.
- The index is shared: a folder already indexed as part of a parent folder isn't indexed again.
- Skip files with gitignore patterns, e.g. `--exclude '*.png' --exclude Archive/`. Hidden files and directories are skipped by default.
- Don't run rclip in the home directory or a filesystem root unless the user asks: it would index every image there.

Run `rclip --help` for all options.
