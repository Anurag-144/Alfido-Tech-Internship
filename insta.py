import os
from collections import Counter
import re
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

# ============================================================================
# LOAD ALL INSTAGRAM DATA FILES
# ============================================================================
print("="*80)
print("INSTAGRAM DATA ANALYSIS - MULTIPLE FILES")
print("="*80)

# List of files to load
files = {
    'comments': 'comments.csv',
    'follows': 'follows.csv',
    'likes': 'likes.csv',
    'photo_tags': 'photo_tags.csv',
    'photos': 'photos.csv',
    'tags': 'tags.csv',
    'users': 'users.csv'
}

# Load all files
data = {}
for name, filename in files.items():
    try:
        # Try UTF-8 encoding first
        df = pd.read_csv(filename, encoding='utf-8')
        data[name] = df
        print(f"✓ Loaded {name}: {df.shape[0]} rows, {df.shape[1]} columns")
    except UnicodeDecodeError:
        try:
            # Try latin-1 encoding if UTF-8 fails
            df = pd.read_csv(filename, encoding='latin-1')
            data[name] = df
            print(
                f"✓ Loaded {name} (latin-1): {df.shape[0]} rows, {df.shape[1]} columns")
        except Exception as e:
            print(f"✗ Error loading {filename}: {str(e)}")
    except FileNotFoundError:
        print(f"✗ File not found: {filename}")
    except Exception as e:
        print(f"✗ Error loading {filename}: {str(e)}")

print(f"\nSuccessfully loaded {len(data)} files")

# ============================================================================
# EXPLORE DATA STRUCTURE
# ============================================================================
print("\n" + "="*80)
print("DATA STRUCTURE OVERVIEW")
print("="*80)

for name, df in data.items():
    print(f"\n{name.upper()} ({len(df)} rows)")
    print("-" * 40)
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head(3))
    print(f"\nData types:")
    print(df.dtypes)

# ============================================================================
# ANALYZE PHOTOS/POSTS
# ============================================================================
if 'photos' in data:
    print("\n" + "="*80)
    print("PHOTO/POST ANALYSIS")
    print("="*80)

    photos = data['photos'].copy()

    # Convert timestamp columns if they exist
    time_cols = [col for col in photos.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    for col in time_cols:
        try:
            photos[col] = pd.to_datetime(photos[col])
            print(f"✓ Converted {col} to datetime")
        except:
            pass

    print(f"\nTotal photos/posts: {len(photos)}")

    # Analyze by time if timestamp exists
    if time_cols:
        time_col = time_cols[0]
        photos['date'] = photos[time_col].dt.date
        photos['hour'] = photos[time_col].dt.hour
        photos['day_of_week'] = photos[time_col].dt.day_name()
        photos['month'] = photos[time_col].dt.month_name()
        photos['year'] = photos[time_col].dt.year

        print(f"\nPosts over time:")
        print(photos['year'].value_counts().sort_index())

# ============================================================================
# ANALYZE LIKES
# ============================================================================
if 'likes' in data:
    print("\n" + "="*80)
    print("LIKES ANALYSIS")
    print("="*80)

    likes = data['likes'].copy()
    print(f"\nTotal likes: {len(likes)}")

    # Convert timestamp if exists
    time_cols = [col for col in likes.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    if time_cols:
        try:
            likes[time_cols[0]] = pd.to_datetime(likes[time_cols[0]])
            likes['date'] = likes[time_cols[0]].dt.date
            likes['hour'] = likes[time_cols[0]].dt.hour

            # Likes per post (if there's a post ID or photo reference)
            if 'photos' in data:
                # Try to match with photos
                photo_id_col = [
                    col for col in likes.columns if 'photo' in col.lower() or 'post' in col.lower()]
                if photo_id_col:
                    likes_per_post = likes[photo_id_col[0]].value_counts()
                    print(
                        f"\nAverage likes per post: {likes_per_post.mean():.1f}")
                    print(
                        f"Median likes per post: {likes_per_post.median():.1f}")
                    print(f"Max likes on a post: {likes_per_post.max()}")
        except:
            pass

# ============================================================================
# ANALYZE COMMENTS
# ============================================================================
if 'comments' in data:
    print("\n" + "="*80)
    print("COMMENTS ANALYSIS")
    print("="*80)

    comments = data['comments'].copy()
    print(f"\nTotal comments: {len(comments)}")

    # Convert timestamp if exists
    time_cols = [col for col in comments.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    if time_cols:
        try:
            comments[time_cols[0]] = pd.to_datetime(comments[time_cols[0]])
            comments['date'] = comments[time_cols[0]].dt.date
            comments['hour'] = comments[time_cols[0]].dt.hour

            # Comments per post
            if 'photos' in data:
                photo_id_col = [col for col in comments.columns if 'photo' in col.lower(
                ) or 'post' in col.lower()]
                if photo_id_col:
                    comments_per_post = comments[photo_id_col[0]].value_counts(
                    )
                    print(
                        f"\nAverage comments per post: {comments_per_post.mean():.1f}")
                    print(
                        f"Median comments per post: {comments_per_post.median():.1f}")
                    print(f"Max comments on a post: {comments_per_post.max()}")
        except:
            pass

    # Analyze comment text if available
    text_col = [col for col in comments.columns if 'text' in col.lower(
    ) or 'comment' in col.lower() or 'message' in col.lower()]
    if text_col:
        comments['comment_length'] = comments[text_col[0]].astype(
            str).apply(len)
        print(
            f"\nAverage comment length: {comments['comment_length'].mean():.1f} characters")

# ============================================================================
# ANALYZE FOLLOWERS
# ============================================================================
if 'follows' in data:
    print("\n" + "="*80)
    print("FOLLOWERS ANALYSIS")
    print("="*80)

    follows = data['follows'].copy()
    print(f"\nTotal followers/following: {len(follows)}")

    # Check if timestamp exists
    time_cols = [col for col in follows.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    if time_cols:
        try:
            follows[time_cols[0]] = pd.to_datetime(follows[time_cols[0]])
            follows['date'] = follows[time_cols[0]].dt.date
            follows['month_year'] = follows[time_cols[0]].dt.to_period('M')

            # Follower growth over time
            follower_growth = follows.groupby('month_year').size()
            print(f"\nFollower growth by month:")
            print(follower_growth.tail(6))
        except:
            pass

# ============================================================================
# ANALYZE TAGS
# ============================================================================
if 'tags' in data:
    print("\n" + "="*80)
    print("TAGS/HASHTAGS ANALYSIS")
    print("="*80)

    tags = data['tags'].copy()
    print(f"\nTotal tags: {len(tags)}")

    # Find tag column
    tag_col = [col for col in tags.columns if 'tag' in col.lower()
               or 'name' in col.lower()]
    if tag_col:
        tag_counts = tags[tag_col[0]].value_counts()
        print(f"\nTop 15 most used tags:")
        print(tag_counts.head(15))

# ============================================================================
# ANALYZE USERS (Who interacted with your content)
# ============================================================================
if 'users' in data:
    print("\n" + "="*80)
    print("USER INTERACTION ANALYSIS")
    print("="*80)

    users = data['users'].copy()
    print(f"\nTotal unique users: {len(users)}")

# ============================================================================
# COMBINED ENGAGEMENT ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("COMBINED ENGAGEMENT METRICS")
print("="*80)

if 'photos' in data and 'likes' in data and 'comments' in data:
    photos = data['photos'].copy()
    likes = data['likes'].copy()
    comments = data['comments'].copy()

    # Get photo ID column
    photo_id_photos = [col for col in photos.columns if 'id' in col.lower()]
    photo_id_likes = [
        col for col in likes.columns if 'photo' in col.lower() or 'post' in col.lower()]
    photo_id_comments = [
        col for col in comments.columns if 'photo' in col.lower() or 'post' in col.lower()]

    if photo_id_photos and photo_id_likes and photo_id_comments:
        # Count likes per photo
        likes_count = likes.groupby(
            photo_id_likes[0]).size().reset_index(name='likes_count')
        comments_count = comments.groupby(
            photo_id_comments[0]).size().reset_index(name='comments_count')

        # Merge with photos
        engagement_df = photos.copy()
        engagement_df = engagement_df.merge(
            likes_count, left_on=photo_id_photos[0], right_on=photo_id_likes[0], how='left')
        engagement_df = engagement_df.merge(
            comments_count, left_on=photo_id_photos[0], right_on=photo_id_comments[0], how='left')

        engagement_df['likes_count'] = engagement_df['likes_count'].fillna(0)
        engagement_df['comments_count'] = engagement_df['comments_count'].fillna(
            0)
        engagement_df['total_engagement'] = engagement_df['likes_count'] + \
            engagement_df['comments_count']

        print(f"\nEngagement Statistics:")
        print(
            f"Average likes per post: {engagement_df['likes_count'].mean():.1f}")
        print(
            f"Average comments per post: {engagement_df['comments_count'].mean():.1f}")
        print(
            f"Average total engagement: {engagement_df['total_engagement'].mean():.1f}")
        print(f"\nTop 10 most engaging posts:")
        print(engagement_df.nlargest(10, 'total_engagement')[
              ['likes_count', 'comments_count', 'total_engagement']])

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

fig = plt.figure(figsize=(18, 12))
plot_num = 1

# Plot 1: Total Engagement Metrics
if 'likes' in data and 'comments' in data:
    plt.subplot(3, 3, plot_num)
    metrics = {
        'Likes': len(data['likes']),
        'Comments': len(data['comments']),
    }
    if 'follows' in data:
        metrics['Follows'] = len(data['follows'])

    colors = sns.color_palette("husl", len(metrics))
    plt.pie(metrics.values(), labels=metrics.keys(),
            autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Total Activity Distribution', fontsize=14, fontweight='bold')
    plot_num += 1

# Plot 2: Posts over time
if 'photos' in data:
    photos = data['photos'].copy()
    time_cols = [col for col in photos.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    if time_cols:
        try:
            photos[time_cols[0]] = pd.to_datetime(photos[time_cols[0]])
            photos['month_year'] = photos[time_cols[0]].dt.to_period('M')
            posts_over_time = photos.groupby('month_year').size()

            plt.subplot(3, 3, plot_num)
            plt.plot(range(len(posts_over_time)), posts_over_time.values,
                     marker='o', linewidth=2, markersize=6, color='#3498db')
            plt.fill_between(range(len(posts_over_time)),
                             posts_over_time.values, alpha=0.3, color='#3498db')
            plt.title('Posts Over Time', fontsize=14, fontweight='bold')
            plt.xlabel('Time Period')
            plt.ylabel('Number of Posts')
            plt.xticks(rotation=45, ha='right')
            plt.grid(alpha=0.3)
            plot_num += 1
        except:
            pass

# Plot 3: Likes distribution per post
if 'likes' in data:
    likes = data['likes'].copy()
    photo_id_col = [
        col for col in likes.columns if 'photo' in col.lower() or 'post' in col.lower()]
    if photo_id_col:
        likes_per_post = likes[photo_id_col[0]].value_counts()

        plt.subplot(3, 3, plot_num)
        plt.hist(likes_per_post.values, bins=30,
                 color='#e74c3c', edgecolor='black', alpha=0.7)
        plt.axvline(likes_per_post.mean(), color='darkred', linestyle='--',
                    linewidth=2, label=f'Mean: {likes_per_post.mean():.1f}')
        plt.title('Likes Distribution per Post',
                  fontsize=14, fontweight='bold')
        plt.xlabel('Number of Likes')
        plt.ylabel('Number of Posts')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plot_num += 1

# Plot 4: Comments distribution per post
if 'comments' in data:
    comments = data['comments'].copy()
    photo_id_col = [col for col in comments.columns if 'photo' in col.lower(
    ) or 'post' in col.lower()]
    if photo_id_col:
        comments_per_post = comments[photo_id_col[0]].value_counts()

        plt.subplot(3, 3, plot_num)
        plt.hist(comments_per_post.values, bins=30,
                 color='#9b59b6', edgecolor='black', alpha=0.7)
        plt.axvline(comments_per_post.mean(), color='darkviolet', linestyle='--',
                    linewidth=2, label=f'Mean: {comments_per_post.mean():.1f}')
        plt.title('Comments Distribution per Post',
                  fontsize=14, fontweight='bold')
        plt.xlabel('Number of Comments')
        plt.ylabel('Number of Posts')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plot_num += 1

# Plot 5: Activity by hour (likes)
if 'likes' in data:
    likes = data['likes'].copy()
    time_cols = [col for col in likes.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    if time_cols:
        try:
            likes[time_cols[0]] = pd.to_datetime(likes[time_cols[0]])
            likes['hour'] = likes[time_cols[0]].dt.hour
            hourly_likes = likes.groupby('hour').size()

            plt.subplot(3, 3, plot_num)
            colors = plt.cm.viridis(np.linspace(0, 1, 24))
            plt.bar(hourly_likes.index, hourly_likes.values, color=colors)
            plt.title('Likes by Hour of Day', fontsize=14, fontweight='bold')
            plt.xlabel('Hour')
            plt.ylabel('Number of Likes')
            plt.grid(axis='y', alpha=0.3)
            plot_num += 1
        except:
            pass

# Plot 6: Activity by day of week (likes)
if 'likes' in data:
    likes = data['likes'].copy()
    time_cols = [col for col in likes.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    if time_cols:
        try:
            likes[time_cols[0]] = pd.to_datetime(likes[time_cols[0]])
            likes['day_of_week'] = likes[time_cols[0]].dt.day_name()
            days_order = ['Monday', 'Tuesday', 'Wednesday',
                          'Thursday', 'Friday', 'Saturday', 'Sunday']
            daily_likes = likes.groupby('day_of_week').size()
            daily_likes = daily_likes.reindex(
                [d for d in days_order if d in daily_likes.index])

            plt.subplot(3, 3, plot_num)
            colors = sns.color_palette("coolwarm", len(daily_likes))
            plt.bar(range(len(daily_likes)), daily_likes.values, color=colors)
            plt.xticks(range(len(daily_likes)),
                       daily_likes.index, rotation=45, ha='right')
            plt.title('Likes by Day of Week', fontsize=14, fontweight='bold')
            plt.ylabel('Number of Likes')
            plt.grid(axis='y', alpha=0.3)
            plot_num += 1
        except:
            pass

# Plot 7: Top hashtags
if 'tags' in data:
    tags = data['tags'].copy()
    tag_col = [col for col in tags.columns if 'tag' in col.lower()
               or 'name' in col.lower()]
    if tag_col:
        top_tags = tags[tag_col[0]].value_counts().head(15)

        plt.subplot(3, 3, plot_num)
        colors = sns.color_palette("Set3", len(top_tags))
        plt.barh(range(len(top_tags)), top_tags.values, color=colors)
        plt.yticks(range(len(top_tags)), top_tags.index, fontsize=9)
        plt.title('Top 15 Hashtags Used', fontsize=14, fontweight='bold')
        plt.xlabel('Frequency')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plot_num += 1

# Plot 8: Follower growth
if 'follows' in data:
    follows = data['follows'].copy()
    time_cols = [col for col in follows.columns if 'time' in col.lower()
                 or 'date' in col.lower()]
    if time_cols:
        try:
            follows[time_cols[0]] = pd.to_datetime(follows[time_cols[0]])
            follows['month_year'] = follows[time_cols[0]].dt.to_period('M')
            follower_growth = follows.groupby('month_year').size().cumsum()

            plt.subplot(3, 3, plot_num)
            plt.plot(range(len(follower_growth)), follower_growth.values,
                     marker='o', linewidth=2, markersize=6, color='#2ecc71')
            plt.fill_between(range(len(follower_growth)),
                             follower_growth.values, alpha=0.3, color='#2ecc71')
            plt.title('Cumulative Follower Growth',
                      fontsize=14, fontweight='bold')
            plt.xlabel('Time Period')
            plt.ylabel('Total Followers')
            plt.grid(alpha=0.3)
            plot_num += 1
        except:
            pass

# Plot 9: Engagement comparison
if 'photos' in data and 'likes' in data and 'comments' in data:
    try:
        plt.subplot(3, 3, plot_num)
        top_posts = engagement_df.nlargest(10, 'total_engagement')
        x = np.arange(len(top_posts))
        width = 0.35

        plt.bar(x - width/2, top_posts['likes_count'],
                width, label='Likes', color='#e74c3c', alpha=0.8)
        plt.bar(x + width/2, top_posts['comments_count'],
                width, label='Comments', color='#9b59b6', alpha=0.8)
        plt.title('Top 10 Posts: Likes vs Comments',
                  fontsize=14, fontweight='bold')
        plt.xlabel('Post Rank')
        plt.ylabel('Count')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plot_num += 1
    except:
        pass

plt.tight_layout()
plt.savefig('instagram_comprehensive_analysis.png',
            dpi=300, bbox_inches='tight')
print("✓ Saved: instagram_comprehensive_analysis.png")
plt.show()

# ============================================================================
# EXPORT SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("EXPORTING SUMMARY REPORT")
print("="*80)

with open('instagram_analysis_summary.txt', 'w', encoding='utf-8') as f:
    f.write("INSTAGRAM DATA ANALYSIS SUMMARY REPORT\n")
    f.write("="*80 + "\n\n")
    f.write(
        f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    f.write("FILES ANALYZED:\n")
    f.write("-"*80 + "\n")
    for name, df in data.items():
        f.write(f"{name}: {len(df)} records\n")

    f.write("\n\nKEY METRICS:\n")
    f.write("-"*80 + "\n")

    if 'photos' in data:
        f.write(f"Total Posts: {len(data['photos'])}\n")

    if 'likes' in data:
        f.write(f"Total Likes: {len(data['likes'])}\n")
        if photo_id_likes:
            likes_per_post = data['likes'][photo_id_likes[0]].value_counts()
            f.write(f"Average Likes per Post: {likes_per_post.mean():.1f}\n")

    if 'comments' in data:
        f.write(f"Total Comments: {len(data['comments'])}\n")
        if photo_id_comments:
            comments_per_post = data['comments'][photo_id_comments[0]].value_counts(
            )
            f.write(
                f"Average Comments per Post: {comments_per_post.mean():.1f}\n")

    if 'follows' in data:
        f.write(f"Total Followers/Following: {len(data['follows'])}\n")

    if 'tags' in data:
        f.write(f"Total Tags Used: {len(data['tags'])}\n")

    f.write("\n\nINSIGHTS:\n")
    f.write("-"*80 + "\n")

    if 'photos' in data and 'likes' in data and 'comments' in data:
        avg_engagement = engagement_df['total_engagement'].mean()
        f.write(
            f"✓ Average engagement per post: {avg_engagement:.1f} interactions\n")

        if engagement_df['likes_count'].mean() > 0:
            ratio = engagement_df['comments_count'].mean(
            ) / engagement_df['likes_count'].mean()
            f.write(f"✓ Comment-to-like ratio: {ratio:.2%}\n")

    if 'likes' in data:
        time_cols = [col for col in data['likes'].columns if 'time' in col.lower(
        ) or 'date' in col.lower()]
        if time_cols:
            try:
                likes_temp = data['likes'].copy()
                likes_temp[time_cols[0]] = pd.to_datetime(
                    likes_temp[time_cols[0]])
                likes_temp['hour'] = likes_temp[time_cols[0]].dt.hour
                best_hour = likes_temp.groupby('hour').size().idxmax()
                f.write(f"✓ Best hour for engagement: {best_hour}:00\n")
            except:
                pass

print("✓ Saved: instagram_analysis_summary.txt")

# Save engagement data if available
if 'photos' in data and 'likes' in data and 'comments' in data:
    try:
        engagement_df.to_csv('instagram_engagement_data.csv', index=False)
        print("✓ Saved: instagram_engagement_data.csv")
    except:
        pass

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
print("\nGenerated files:")
print("  • instagram_comprehensive_analysis.png - Visual dashboard")
print("  • instagram_analysis_summary.txt - Text summary report")
if 'photos' in data and 'likes' in data and 'comments' in data:
    print("  • instagram_engagement_data.csv - Detailed engagement metrics")
