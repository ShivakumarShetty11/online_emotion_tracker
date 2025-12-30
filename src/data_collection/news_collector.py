from newsapi import NewsApiClient
import pandas as pd
from datetime import datetime, timedelta

# Replace with your API key
API_KEY = 'your_newsapi_key'

newsapi = NewsApiClient(api_key=API_KEY)

def collect_news(query, from_date=None, to_date=None):
    if not from_date:
        from_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
    if not to_date:
        to_date = datetime.now().strftime('%Y-%m-%d')
    
    articles = newsapi.get_everything(q=query, from_param=from_date, to=to_date, language='en')
    data = []
    for article in articles['articles']:
        data.append({
            'title': article['title'],
            'description': article['description'],
            'content': article['content'],
            'publishedAt': article['publishedAt']
        })
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = collect_news("AI sentiment")
    df.to_csv('data/news.csv', index=False)