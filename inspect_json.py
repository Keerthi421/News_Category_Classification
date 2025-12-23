import json

# Load the JSON Lines file
data = []
with open('News_Category_Dataset_v3.json', 'r') as f:
    for line in f:
        data.append(json.loads(line.strip()))

print('Type:', type(data))
print('Length:', len(data))
if data:
    print('First item keys:', list(data[0].keys()))
    print('First item sample:', data[0])
    # Check categories
    categories = set(item['category'] for item in data[:1000])  # sample first 1000
    print('Sample categories:', sorted(categories))