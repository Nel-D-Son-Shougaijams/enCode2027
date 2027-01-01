# Dataset Preparation Notes (`D:\Datasets\Final`)

This file documents how each dataset used in the training of the AI agents was derived from its
original file, including header renames, added fields, dropped fields, formulas,
row counts, and known caveats.

Note: to recreate the training of data similar to how it was done originally, The machine needs to have ~90-100GB free storage available for managing the Datasets. (245GB Hard drive was used for preparing data originally)

## Target schema

Required fields:

```
post_id, user_id, date, caption, views, followers
```

## Current inventory (verified)

| File | Rows | Cols | Size (bytes) |
|---|---:|---:|---:|
| `TikTok-10M.csv` | 5,965,284 | 56 | 15,167,573,642 |
| `youtube_trends.csv` | 53,192,369 | 16 | 57,599,571,457 |
| `instagram_data.csv` | 11,692 | 14 | 9,129,010 |
| `Instagram_Analytics.csv` | 29,999 | 23 | 4,130,514 |
| `Instagram - Posts.csv` | 1,000 | 10 | 553,584 |

`youtube_trends.csv` row count was measured with DuckDB using the same CSV parser options
used to prepare the file. Small-file row counts were measured directly with
Python's CSV reader.

---

## 1. `TikTok-10M.csv`

### Original
- Source: `https://huggingface.co/datasets/The-data-company/TikTok-10M`
- Rows: 5,965,284 (verified during transformation: copied rows == aggregated
  video count)
- Columns: 55
- Size: 15,207,102,110 bytes
- Original header:

```
id, collected_time, create_time, desc, duet_display, duet_enabled,
duet_info_duet_from_id, is_ad, item_comment_status, item_mute,
item_control_can_repost, official_item, original_item, share_enabled, playlist_id,
stitch_display, stitch_enabled, diversification_id, stats_time, collect_count,
comment_count, digg_count, play_count, share_count, vq_score, duration, share_cover,
poi_id, poi_name, address, city, city_code, country_code, poi_category,
father_poi_id, father_poi_name, poi_tt_type_code, poi_tt_type_name_medium,
poi_tt_type_name_super, poi_tt_type_name_tiny, user_id, user_avatar_larger,
user_avatar_medium, user_avatar_thumb, user_tt_seller, user_verified, challenges,
music_id, music_title, music_album, music_author_name, music_duration,
music_original, music_play_url, url
```

### Changes made
1. **Added `followers` column** at the end (computed deterministically per creator
   from average views and average likes; no random values).
   - Grouping key: `user_id`
   - `avg_views` = average `play_count` across all of the creator's videos
   - `avg_likes` = average `digg_count` across all of the creator's videos
   - Formula:
     ```
     followers = round(sqrt(10 * avg_views * avg_likes))
     ```
   - Rationale: likes ~5% of followers (`20 * avg_likes`) and average video
     views ~2x followers (`0.5 * avg_views`); geometric mean =
     `sqrt(10 * avg_views * avg_likes)`. Creators with missing/zero stats get `0`.
   - Script: `add_tiktok_followers.py` (two-pass streaming DuckDB).
   - Result: 1,880,492 unique creators across 5,965,284 videos.
2. **Renamed 7 fields** (headers changed, values unchanged):
   | Original | Renamed to |
   |---|---|
   | `id` | `post_id` |
   | `create_time` | `date` |
   | `desc` | `caption` |
   | `play_count` | `views` |
   | `digg_count` | `likes` |
   | `comment_count` | `comments` |
   | `share_count` | `shares` |
3. **Preserved** all other original columns (56 columns total now: 55 original
   + `followers`). Row count preserved (5,965,284).
4. Header/CSV formatting:
   - The DuckDB rewrite in the followers step re-serialized the CSV (quoting
     normalized; 15,167,573,642 bytes after rewrite).
   - The 7 header renames were patched in place afterwards by
     `rename_headers_inplace.py`, keeping the header byte length constant via
     selective quoting; data rows were not touched by the rename step.
   - Row order may differ from the original after the DuckDB rewrite.

### Final schema status
- Required: `post_id, user_id, date, caption, views, followers` — all present.
- Optional present: `likes, comments, shares`.
- Optional absent: `username, platform`.

---

## 2. `youtube_trends.csv` (YouTube)

- Original Source: `https://databank.illinois.edu/datafiles/2lj91`
  `D:\Datasets\Youtube` now only contains `youtube_trends.tar.bz2`.
- Original size: 58,562,181,632 bytes
- Original columns: 15 (quoted header)
- Original header:

```
collection_date, region_code, rank, video_id, title, description, published_at,
channel_id, channel_title, category_id, default_language, default_audio_language,
live_broadcast_content, view_count, comment_count
```

- Original row count: not recorded before deletion.

### Changes made
1. **Renamed 7 fields**:
   | Original | Renamed to |
   |---|---|
   | `video_id` | `post_id` |
   | `channel_id` | `user_id` |
   | `published_at` | `date` |
   | `title` | `caption` |
   | `channel_title` | `username` |
   | `view_count` | `views` |
   | `comment_count` | `comments` |
2. **Added `followers` column** at the end, computed deterministically per
   creator (`user_id` / YouTube channel) from average views and average comments
   (this dataset has no likes column):
   - `avg_views` = average `views`
   - `avg_comments` = average `comments`
   - Formula:
     ```
     if avg_views > 0 and avg_comments > 0:
         followers = round(50 * sqrt(avg_views * avg_comments))
     elif avg_views > 0:
         followers = round(2.5 * avg_views)   # fallback when comments are 0
     else:
         followers = 0
     ```
   - Rationale: YouTube comments are typically ~0.2-0.3% of views, so
     `sqrt(avg_views * avg_comments) ~ avg_views / 20`; multiplying by 50 gives
     ~2.5x average views, a reasonable subscriber estimate. Fallback avoids
     assigning 0 followers to channels with views but zero comments.
   - Script: `add_part1_followers.py` (DuckDB streaming with low-RAM settings:
     `memory_limit='768MB'`, `threads=1`, spill directory on `E:`).
   - Row count after final rewrite and verification: **53,192,369 rows**
     (re-counted directly for this README).
3. **Kept** the columns not listed in the rename map:
   `collection_date`, `description`, `region_code`, `rank`, `category_id`,
   `default_language`, `default_audio_language`, `live_broadcast_content`.
4. **Formatting / history**:
   - Header was first renamed in place with same-byte-length padding (24 blank
     lines after the header) because the renamed header was shorter than the
     original.
   - The followers step (`add_part1_followers.py`) then read the file with
     DuckDB and wrote a fresh CSV (temp file + verified row count + atomic
     replace). This removed the blank-line padding and re-serialized the file:
     final header is unquoted, LF line endings, 16 columns, 57,599,571,457 bytes.
   - The script uses `ignore_errors=true`/`strict_mode=false` with explicit
     `delim=',', quote='"', escape='"'` and `max_line_size=16777216`; any
     malformed rows skipped by DuckDB would not appear in the final file.
   - Row order may differ from the original after the DuckDB rewrite.

### Final schema status
- Required: `post_id, user_id, date, caption, views, followers` — all present.
- Optional present: `username, comments`.
- Optional absent: `likes, shares, platform`.

---

## 3. `instagram_data.csv`

### Original
- Source: `https://www.kaggle.com/datasets/propriyam/instagram-data` (still exists; verified directly)
- Rows: 11,692
- Columns: 14
- Size: 9,140,767 bytes
- Header:

```
owner_id, owner_username, shortcode, is_video, caption, comments, likes,
created_at, location, imageUrl, multiple_images, username, followers, following
```

### Changes made
1. **Renamed 4 fields**:
   | Original | Renamed to |
   |---|---|
   | `owner_id` | `user_id` |
   | `shortcode` | `post_id` |
   | `likes` | `views` |
   | `created_at` | `date` |
2. **Values otherwise unchanged** (11,692 rows before and after; 11,677 rows are
   cell-for-cell identical). The 15 other rows differ only in `caption` line
   endings (`\r\n`/`\r` normalized to `\n`).
3. File size changed from 9,140,767 to 9,129,010 bytes (line-ending/rewrite
   normalization).

### Caveats
- The current `views` column contains the values that were originally in the
  `likes` column (e.g., first rows: `16382`, `9267`). There was no original view
  count column in this dataset, so `views` is **likes data renamed**, not true
  views.
- `likes` no longer exists by that name.

### Final schema status
- Required: `post_id, user_id, date, caption, views, followers` — all present by name
  (with the `views` caveat above).
- Optional present: `username, comments`.
- Optional absent: `likes, shares, platform`.

---

## 4. `Instagram_Analytics.csv`

### Original
- Path: `https://www.kaggle.com/datasets/kundanbedmutha/instagram-analytics-dataset/data` (still exists; verified directly)
- Rows: 29,999
- Columns: 23
- Size: 4,130,524 bytes
- Header:

```
post_id, account_id, account_type, follower_count, media_type, content_category,
traffic_source, has_call_to_action, post_datetime, post_date, post_hour,
day_of_week, likes, comments, shares, saves, reach, impressions, engagement_rate,
followers_gained, caption_length, hashtags_count, performance_bucket_label
```

### Changes made
1. **Renamed 5 fields**:
   | Original | Renamed to |
   |---|---|
   | `account_id` | `user_id` |
   | `follower_count` | `followers` |
   | `content_category` | `caption` |
   | `post_date` | `date` |
   | `likes` | `views` |
2. **Values unchanged**: all 29,999 rows are positionally cell-for-cell
   identical to the original; only the header names changed.
3. File size 4,130,524 → 4,130,514 bytes (header length change).

### Caveats
- `caption` currently contains the original `content_category` values
  (e.g., `Technology`, `Fitness`), not actual post caption text.
- `views` currently contains the original `likes` values (e.g., `194`, `449`),
  not true view counts. True view count is not available in this dataset
  (`impressions` and `reach` are separate columns and were left as-is).
- Original `likes` and `content_category` column names no longer exist.

### Final schema status
- Required: `post_id, user_id, date, caption, views, followers` — all present by name
  (with `caption`/`views` caveats above).
- Optional present: `comments, shares`.
- Optional absent: `username, likes, platform`.

---

## 5. `Instagram - Posts.csv`

### Original
- Path: `https://github.com/luminati-io/Instagram-Posts-dataset-samples` (still exists; verified directly)
- Rows: 1,000
- Columns: 40
- Size: 8,453,871 bytes
- Original header:

```
url, user_posted, description, hashtags, num_comments, date_posted, likes,
photos, videos, location, latest_comments, post_id, discovery_input,
has_handshake, shortcode, content_type, pk, content_id, engagement_score_view,
thumbnail, video_view_count, product_type, coauthor_producers, tagged_users,
video_play_count, followers, posts_count, profile_image_link, is_verified,
is_paid_partnership, partnership_details, user_posted_id, post_content, audio,
profile_url, videos_duration, images, alt_text, photos_number, audio_url
```

### Changes made
1. **Reduced to the canonical 10-column schema** (dropped 31 non-schema columns):
   - `post_id` (kept)
   - `user_posted_id` → `user_id`
   - `user_posted` → `username`
   - `date_posted` → `date`
   - `description` → `caption`
   - `video_view_count` → `views`
   - `likes` (kept)
   - `num_comments` → `comments`
   - `followers` (kept)
   - **added** `platform` = `"instagram"`
2. **Dropped columns** (not in required/optional schema):
   `url`, `hashtags`, `photos`, `videos`, `location`, `latest_comments`,
   `discovery_input`, `has_handshake`, `shortcode`, `content_type`, `pk`,
   `content_id`, `engagement_score_view`, `thumbnail`, `product_type`,
   `coauthor_producers`, `tagged_users`, `video_play_count`, `posts_count`,
   `profile_image_link`, `is_verified`, `is_paid_partnership`,
   `partnership_details`, `post_content`, `audio`, `profile_url`,
   `videos_duration`, `images`, `alt_text`, `photos_number`, `audio_url`.
3. **Verified**: all 1,000 data rows match the mapped original values exactly
   (row count 1,000 → 1,000).
   - `views` uses `video_view_count`; `video_play_count` was not used and empty
     values remain empty.
   - Missing `likes` values remain empty.

### Final schema status
- Required: `post_id, user_id, date, caption, views, followers` — all present.
- Optional present: `username, likes, comments, platform`.
- Optional absent: `shares`.

---

## Scripts in this folder

| Script | Purpose |
|---|---|
| `rename_headers_inplace.py` | Fast in-place header renames using equal-byte-length header rewriting (selective quoting / blank-line padding) without touching data rows. |
| `add_part1_followers.py` | Low-RAM DuckDB script that adds computed `followers` to Part1 from average `views` and `comments`; uses 768 MB memory limit, 1 thread, disk spill. Field renames themselves were done by `rename_headers_inplace.py`. |

(`add_tiktok_followers.py` was used during preparation to compute the TikTok
`followers` column.)