"""
分析打板客网站的网络请求，寻找真实的数据API
"""
import requests
from bs4 import BeautifulSoup
import json
import re

# 测试首页，查找可能的API端点线索
url = "https://www.dabanke.com/"
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

print("分析打板客网站...")
print("=" * 60)

response = requests.get(url, headers=headers, timeout=30)
soup = BeautifulSoup(response.text, 'html.parser')

# 查找所有script标签
scripts = soup.find_all('script')
print(f"找到 {len(scripts)} 个script标签")

# 查找可能包含API路径或数据的script
for i, script in enumerate(scripts):
    src = script.get('src', '')
    content = script.string or ''

    # 查找API相关的内容
    if 'api' in src.lower() or 'data' in src.lower():
        print(f"\nScript {i}: {src}")

    if content:
        # 查找可能的API端点
        api_patterns = [
            r'["\']https?://[^"\']*api[^"\']*["\']',
            r'["\']https?://www\.dabanke\.com/[^"\']*["\']',
            r'fetch\(["\']([^"\']+)["\']',
            r'axios\.[get|post]\(["\']([^"\']+)["\']'
        ]

        for pattern in api_patterns:
            matches = re.findall(pattern, content)
            if matches:
                print(f"\nScript {i} 发现URL:")
                for match in matches[:3]:  # 只显示前3个
                    print(f"  {match}")

# 查找data-属性中可能包含API信息
elements_with_data = soup.find_all(attrs={'data-api': True})
if elements_with_data:
    print(f"\n找到 {len(elements_with_data)} 个带有data-api属性的元素")
    for elem in elements_with_data[:5]:
        print(f"  {elem.get('data-api')}")

# 尝试常见的API模式
print("\n\n尝试常见的API端点...")
print("-" * 60)

# 可能的API端点
test_urls = [
    "https://www.dabanke.com/api/home",
    "https://www.dabanke.com/api/data",
    "https://www.dabanke.com/data/index.json",
    "https://www.dabanke.com/data/20260930.json",
]

for test_url in test_urls:
    try:
        r = requests.get(test_url, headers=headers, timeout=5)
        if r.status_code == 200:
            print(f"✓ {test_url} - {r.status_code}")
            content_type = r.headers.get('Content-Type', '')
            if 'json' in content_type:
                print(f"  返回JSON数据!")
                data = r.json()
                print(f"  键: {list(data.keys())[:5]}")
        else:
            print(f"✗ {test_url} - {r.status_code}")
    except:
        print(f"✗ {test_url} - 请求失败")

print("\n" + "=" * 60)
print("分析完成!")
print("\n建议:")
print("1. 如果你有浏览器开发者工具，打开 https://www.dabanke.com/?date=20260930")
print("2. 按F12打开开发者工具，切换到Network标签")
print("3. 刷新页面，查找XHR/Fetch请求")
print("4. 找到返回涨停数据的API端点")
print("5. 将API地址告诉我，我可以直接爬取")
