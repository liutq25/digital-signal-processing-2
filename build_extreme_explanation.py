"""Write a standalone optimization explanation from the same report blocks."""
from pathlib import Path
from extreme_report_content import content_extreme

ROOT=Path(__file__).resolve().parent


def main():
    lines=['# 截断感知恢复与边缘推理优化','',
           '本次版本为 V3。未截断主线与 V2 的152次冻结结果保留；V3 新增38次回归与76次新噪声实例检查。',
           '', '[完整114次交互图库](results/extreme/index.html) · [V2理论及历史确认](FINAL_REPORT.md)','']
    for kind,value in content_extreme():
        if kind=='heading':lines.extend(['## '+value,''])
        elif kind=='p':lines.extend([value,''])
        elif kind=='equation':lines.extend(['$$',value[1],'$$',''])
        elif kind=='table':
            headers,rows,_=value
            lines.extend(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
                          *['| '+' | '.join(str(v) for v in row)+' |' for row in rows],''])
        elif kind=='image':lines.extend([f'![{value[1]}](results/extreme/{Path(value[0]).name})',''])
        elif kind=='code':lines.extend(['```powershell',value,'```',''])
    (ROOT/'EXTREME_OPTIMIZATION.md').write_text('\n'.join(lines),encoding='utf-8')
    print(ROOT/'EXTREME_OPTIMIZATION.md')


if __name__=='__main__':main()
