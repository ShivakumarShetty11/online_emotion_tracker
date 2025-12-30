import praw
import pandas as pd

# Replace with your credentials
CLIENT_ID = 'your_client_id'
CLIENT_SECRET = 'your_client_secret'
USER_AGENT = 'sentiment_analysis_bot'

reddit = praw.Reddit(client_id=CLIENT_ID, client_secret=CLIENT_SECRET, user_agent=USER_AGENT)

def collect_reddit_posts(subreddit_name, limit=100):
    subreddit = reddit.subreddit(subreddit_name)
    posts = []
    for post in subreddit.hot(limit=limit):
        posts.append({
            'title': post.title,
            'text': post.selftext,
            'score': post.score,
            'created_utc': post.created_utc
        })
    return pd.DataFrame(posts)

if __name__ == "__main__":
    df = collect_reddit_posts("python", 50)
    df.to_csv('data/reddit_posts.csv', index=False)