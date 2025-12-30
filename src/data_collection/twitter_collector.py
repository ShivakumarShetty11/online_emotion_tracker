import tweepy
import pandas as pd
from datetime import datetime, timedelta

# Replace with your API keys
API_KEY = 'your_api_key'
API_SECRET = 'your_api_secret'
ACCESS_TOKEN = 'your_access_token'
ACCESS_TOKEN_SECRET = 'your_access_token_secret'

auth = tweepy.OAuth1UserHandler(API_KEY, API_SECRET, ACCESS_TOKEN, ACCESS_TOKEN_SECRET)
api = tweepy.API(auth)

def collect_tweets(query, count=100):
    tweets = []
    for tweet in tweepy.Cursor(api.search_tweets, q=query, lang='en').items(count):
        tweets.append({
            'text': tweet.text,
            'created_at': tweet.created_at,
            'user': tweet.user.screen_name
        })
    return pd.DataFrame(tweets)

if __name__ == "__main__":
    df = collect_tweets("sentiment analysis", 50)
    df.to_csv('data/tweets.csv', index=False)