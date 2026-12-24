@echo off
setlocal enabledelayedexpansion

:: 设置起始日期（格式：YYYYMMDD）
set start_date=20241228

:: 获取当前日期（格式：YYYYMMDD）
for /f "tokens=2 delims==" %%I in ('wmic os get localdatetime /value') do set current_date=%%I
set current_date=%current_date:~0,8%

echo 起始日期：%start_date%
echo 当前日期：%current_date%

:: 使用 PowerShell 生成日期列表，保存到临时文件
powershell -command "$start=[datetime]::parseexact('%start_date%','yyyyMMdd',$null); $end=[datetime]::parseexact('%current_date%','yyyyMMdd',$null); for($d=$start;$d -le $end;$d=$d.AddDays(1)) { $d.ToString('yyyyMMdd') }" > "%temp%\dates.txt"

:: 检查临时文件内容（调试时可取消下一行的注释）
:: type "%temp%\dates.txt" & pause

:: 逐行读取日期并执行 Python 脚本
for /f "usebackq delims=" %%d in ("%temp%\dates.txt") do (
    echo 正在处理日期：%%d
    python 2.online_get_train_feature_json.py --date %%d
    if errorlevel 1 (
        echo 日期 %%d 执行失败
    ) else (
        echo 日期 %%d 完成
    )
)

:: 清理临时文件
del "%temp%\dates.txt"
pause