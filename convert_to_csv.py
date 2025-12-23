import json
import pandas as pd

desired_categories = {'BUSINESS', 'POLITICS', 'SPORTS', 'TECH', 'U.S. NEWS', 'WORLD NEWS', 'SCIENCE', 'ENTERTAINMENT', 'CRIME', 'ENVIRONMENT', 'WELLNESS', 'FOOD & DRINK', 'TRAVEL', 'STYLE & BEAUTY', 'EDUCATION', 'MEDIA'}


data = []
with open('News_Category_Dataset_v3.json', 'r') as f:
    for line in f:
        item = json.loads(line.strip())
        if item['category'] in desired_categories:
            # Combine headline and short_description
            text = item['headline'] + ' ' + item['short_description']
            data.append({
                'text': text,
                'category': item['category']
            })

df = pd.DataFrame(data)

df.to_csv('news_data.csv', index=False)

print(f"Filtered data saved to CSV. Shape: {df.shape}")
print(df['category'].value_counts())