# test_search.py
from tools.google_search_tool import google_search

query = "Latest trends in AI safety and alignment"
results = google_search(query)

print("Search Results:")
for i, result in enumerate(results, 1):
    print(f"{i}. {result['title']}")
    print(f"   {result['snippet']}")
    print(f"   {result['url']}")
    print()