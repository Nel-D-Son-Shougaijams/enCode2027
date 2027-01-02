# Dataset Preparation Notes (`D:\Datasets\Final`)

This file documents how each dataset used in the training of the AI agents was derived from its
original file, including header renames, added fields, dropped fields, formulas,
row counts, and known caveats.

## test recreation
# To recreate the training, datasets must be changed in the same way as shown here and then joined. The joined dataset must the  passed onto the train_all.py 
the dataset then could be passed to holdout_test.py to test models by training on 80% data and using the 20% for comparing inference. This script does the following:

It splits by date, with the oldest 80% of posts for training and the newest 20% for testing.
It trains a fresh Influencer Intel model on the 80% only.
It predicts the 20%, using only each creator's earlier posts.
It compares your model with the creator's usual result, their recent average and Qwen, and checks how often real results land inside the 80% range.
Then, a 30mb split must be extracted from the database and fed into the file input in the main app (to recreate the demo video).

## Target schema

Required fields:

```
post_id, user_id, date, caption, views
```

`user_id` is the only creator identifier used by training and inference. `username` / display-name
fields are never model features or output columns; each pipeline drops unneeded columns before
training or inference. Historical rename notes below may mention a renamed `username` column, but
the current scripts ignore and remove it.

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
1. **Renamed 7 fields** (headers changed, values unchanged):
   | Original | Renamed to |
   |---|---|
   | `id` | `post_id` |
   | `create_time` | `date` |
   | `desc` | `caption` |
   | `play_count` | `views` |
   | `digg_count` | `likes` |
   | `comment_count` | `comments` |
   | `share_count` | `shares` |

### Final schema status
- Required: `post_id, user_id, date, caption, views` — all present.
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

### Final schema status
- Required: `post_id, user_id, date, caption, views` — all present.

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
- Required: `post_id, user_id, date, caption, views` — all present by name
  (with the `views` caveat above).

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
- Required: `post_id, user_id, date, caption, views` — all present by name
  (with `caption`/`views` caveats above).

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
- Required: `post_id, user_id, date, caption, views` — all present.

---