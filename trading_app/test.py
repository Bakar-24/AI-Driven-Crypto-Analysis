# import requests

# # CoinGecko API URL
# COINGECKO_API_URL = (
#     "https://api.coingecko.com/api/v3/coins/markets"
#     "?vs_currency=usd&order=market_cap_desc&per_page=30&page=1&sparkline=false"
# )

# def fetch_crypto_data():
#     try:
#         response = requests.get(COINGECKO_API_URL, timeout=10)
#         response.raise_for_status()  # Raise error if request failed
#         data = response.json()

#         # Print basic info for each coin
#         for coin in data:
#             print(f"{coin['name']} ({coin['symbol'].upper()}): ${coin['current_price']}")
#     except Exception as e:
#         print(f"Error fetching data: {e}")

# if __name__ == "__main__":
#     fetch_crypto_data()



# import requests

# url = "https://newsdata.io/api/1/latest?apikey=pub_1ada97deac5b48a3b423f63d1145757b"
# response = requests.get(url)
# data = response.json()
# print(data)


from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key="8598704219:AAF6UqlCUnusL6KpN-Jgh2xEPPDivM1t0-o",
    temperature=0.7
)

response = llm.invoke("Say: API key is working")
print(response.content)
