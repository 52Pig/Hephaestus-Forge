#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查大板客网站的日期导航功能"""

import requests
from bs4 import BeautifulSoup

def check_homepage_navigation():
    """检查首页的日期导航元素"""
    url = "https://www.dabanke.com/"

    print("正在访问首页...")
    response = requests.get(url, timeout=10)
    response.encoding = 'utf-8'

    soup = BeautifulSoup(response.text, 'html.parser')

    # 查找日期导航区域
    dates_nav = soup.find('nav', class_='ladder-dates')
    if dates_nav:
        print("\n找到日期导航区域:")
        print(f"  HTML标签: {dates_nav.name}")
        print(f"  类名: {dates_nav.get('class')}")

        # 查找所有日期链接
        date_links = dates_nav.find_all('a')
        print(f"\n  显示的日期数量: {len(date_links)}")
        if date_links:
            print(f"  最新日期: {date_links[0].text.strip()}")
            print(f"  最早日期: {date_links[-1].text.strip()}")
            print(f"  最早日期URL: {date_links[-1].get('href')}")

        # 查找翻页按钮或"加载更多"按钮
        print("\n查找翻页控制元素:")

        # 查找父容器中的翻页按钮
        parent = dates_nav.parent
        if parent:
            # 查找按钮
            buttons = parent.find_all(['button', 'a'], text=lambda t: t and any(
                keyword in t for keyword in ['更多', '上一页', '下一页', '加载', 'prev', 'next', 'more', 'earlier']
            ))
            if buttons:
                print(f"  找到 {len(buttons)} 个相关按钮:")
                for btn in buttons:
                    print(f"    - {btn.name}: {btn.text.strip()} | href={btn.get('href')} | class={btn.get('class')}")
            else:
                print("  未找到明显的翻页按钮")

            # 查找可能的分页控制元素
            pagination = parent.find_all(['div', 'nav'], class_=lambda c: c and any(
                keyword in str(c).lower() for keyword in ['page', 'pagination', 'nav']
            ))
            if pagination:
                print(f"\n  找到 {len(pagination)} 个分页相关容器:")
                for pag in pagination[:3]:  # 只显示前3个
                    print(f"    - {pag.name}: class={pag.get('class')}")

    # 查找所有可能包含日期控制的元素
    print("\n\n查找所有日期相关的JavaScript数据属性:")
    date_controls = soup.find_all(attrs={'data-date': True})
    date_controls += soup.find_all(attrs={'data-dates': True})
    date_controls += soup.find_all(attrs={'data-calendar': True})

    if date_controls:
        print(f"  找到 {len(date_controls)} 个日期控制元素:")
        for ctrl in date_controls[:5]:
            print(f"    - {ctrl.name}: {ctrl.attrs}")
    else:
        print("  未找到data-date相关的JavaScript控制")

    # 检查是否有日期选择器
    print("\n查找日期选择器:")
    date_inputs = soup.find_all(['input', 'select'], attrs={'type': lambda t: t in ['date', 'datetime']})
    date_inputs += soup.find_all(['input'], attrs={'placeholder': lambda p: p and '日期' in p})

    if date_inputs:
        print(f"  找到 {len(date_inputs)} 个日期输入框:")
        for inp in date_inputs:
            print(f"    - {inp.name}: type={inp.get('type')} | placeholder={inp.get('placeholder')}")
    else:
        print("  未找到日期选择器")

def check_earliest_known_date():
    """检查已知最早日期的页面"""
    print("\n\n" + "="*70)
    print("检查已知最早日期页面 (2026-01-05)")
    print("="*70)

    url = "https://www.dabanke.com/index-20260105.html"
    response = requests.get(url, timeout=10)
    soup = BeautifulSoup(response.text, 'html.parser')

    dates_nav = soup.find('nav', class_='ladder-dates')
    if dates_nav:
        date_links = dates_nav.find_all('a')
        print(f"显示的日期链接数量: {len(date_links)}")
        if date_links:
            print(f"页面上最新日期: {date_links[0].text.strip()}")
            print(f"页面上最早日期: {date_links[-1].text.strip()}")

            # 检查是否有指向更早日期的链接
            for link in date_links[-3:]:
                href = link.get('href', '')
                text = link.text.strip()
                print(f"  {text} -> {href}")

if __name__ == '__main__':
    check_homepage_navigation()
    check_earliest_known_date()
