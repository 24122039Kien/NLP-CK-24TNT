"""All prompts, in Vietnamese and Chinese.

Expert, judge and router prompts follow CAMEC Appendix B (Tables 9, 11, 13). The Chinese
wording is the paper's; the Vietnamese one is our translation. Changes we made:
  * outputs end with "Đáp án: X" / "答案：X", because the benchmarks are multiple choice
    and the paper gives no rule for turning a free-form diagnosis into an option;
  * "diagnosis" became "conclusion" where the item may not be a clinical case;
  * a length limit (about 200 words), so reports fit the token budget;
  * the judge only scores and gives feedback; synthesis is a separate prompt. The totals
    and the refine/synthesize decision are computed in code (CAMEC Eq. 9, Algorithm 1).
"""

from __future__ import annotations

import json

from .data.schema import MCQItem

SYSTEM = {
    "vi": "Bạn là chuyên gia y khoa. Luôn trả lời bằng tiếng Việt.",
    "zh": "你是一名医学专家。请始终用中文回答。",
}

ANSWER_LINE = {
    "vi": "Dòng cuối cùng bắt buộc ghi đúng định dạng:\nĐáp án: <một chữ cái trong {letters}>",
    "zh": "最后一行必须严格按以下格式输出：\n答案：<{letters}中的一个字母>",
}

DIRECT = {
    "vi": "Trả lời câu hỏi trắc nghiệm y khoa sau. Chỉ có một đáp án đúng. Không giải thích.\n\n{question}\n\n{answer_line}",
    "zh": "请回答下面的医学单选题，只有一个正确答案，不要解释。\n\n{question}\n\n{answer_line}",
}

EXPERT = {
    "vi": {
        "cot": """Bạn là chuyên gia suy luận y khoa. Dựa trên mọi thông tin xuất hiện trong đề (triệu chứng, dấu hiệu, diễn tiến, kết quả xét nghiệm…), hãy xây dựng một quá trình suy luận rõ ràng, từng bước, và chọn phương án được thông tin trong đề ủng hộ.
Lưu ý:
- Suy luận phải dựa trên thông tin xuất hiện trong đề;
- Không thêm dữ kiện bệnh nhân mà đề không nhắc đến;
- Quá trình suy luận phải nhất quán logic, cấu trúc rõ ràng, tối đa khoảng 200 từ.

[Câu hỏi]
{question}

[Định dạng đầu ra]
Quá trình suy luận:
1. <phân tích thông tin y khoa then chốt trong đề>
2. <giải thích ý nghĩa của từng thông tin>
3. <liên hệ logic giữa các manh mối>
4. <loại trừ các phương án không phù hợp>
Kết luận: <phương án được ủng hộ và lý do>
{answer_line}""",
        "rag": """Bạn là chuyên gia tổng hợp thông tin y học dựa trên bằng chứng. Dựa trên câu hỏi và các tài liệu y khoa truy xuất được, hãy phân tích và chọn phương án dựa trên bằng chứng.
Lưu ý:
- Ưu tiên nội dung tài liệu liên quan chặt chẽ đến câu hỏi làm bằng chứng;
- Nếu tài liệu mâu thuẫn hoặc không liên quan, phải chỉ rõ và dựa vào thông tin trong đề;
- Khi dùng tài liệu phải ghi nguồn dạng [1], [2], [3];
- Bảo đảm logic nhất quán, tối đa khoảng 200 từ.

[Câu hỏi]
{question}

[Tài liệu tham khảo]
{context}

[Định dạng đầu ra]
Phân tích bằng chứng: <đánh giá chất lượng tài liệu, rút ra bằng chứng cốt lõi>
Kết luận: <phương án phù hợp nhất với bằng chứng, kèm căn cứ>
{answer_line}""",
        "kg": """Bạn là chuyên gia suy luận trên đồ thị tri thức y khoa. Dựa trên đề và đồ thị con được cung cấp, hãy phân tích câu trắc nghiệm một đáp án này theo các quan hệ tri thức có cấu trúc.
Lưu ý:
- Ưu tiên các đường quan hệ bệnh–triệu chứng, xét nghiệm–điều trị trong đồ thị khớp với đề;
- Nếu đồ thị không phủ đủ, có thể bổ sung bằng suy luận y khoa nhưng phải ghi rõ mức độ được đồ thị ủng hộ;
- Chỉ ra xung đột giữa đồ thị và đề nếu có;
- Tính hợp lý lâm sàng được ưu tiên hơn việc khớp đồ thị đơn thuần, tối đa khoảng 200 từ.

[Câu hỏi]
{question}

[Đồ thị tri thức (đồ thị con)]
{context}

[Định dạng đầu ra]
Phân tích đường then chốt: <quan hệ then chốt rút ra từ đồ thị, 1–2 câu>
Kết luận: <phương án được đồ thị ủng hộ và lý do>
{answer_line}""",
    },
    "zh": {
        "cot": """你是一名医学推理专家，你的任务是基于题干中出现的所有信息（如症状、体征、病程、检查结果等），构建一个清晰、逐步的推理过程，并选出由题干信息支持的选项。
请注意：
- 推理需基于题干中出现的信息；
- 不得加入题干未提及的患者事实；
- 推理过程应逻辑一致、结构清晰，不超过约300字。

【问题】
{question}

【输出格式】
推理过程：
1. <逐条分析题干中的关键医学信息>
2. <解释每条信息的意义>
3. <说明不同线索之间的逻辑联系>
4. <排除不符的选项>
结论：<被支持的选项及理由>
{answer_line}""",
        "rag": """你是一名循证医学信息整合专家，你的任务是基于问题与检索到的医学文献证据，进行基于证据的分析并选出正确选项。
请注意：
- 优先使用参考资料中与问题高度相关的内容作为证据；
- 若检索内容存在矛盾或不相关，应明确指出并依赖题干信息；
- 引用参考资料时需以[1]、[2]、[3]标注来源；
- 确保逻辑一致，不超过约300字。

【问题】
{question}

【参考资料】
{context}

【输出格式】
证据分析：<评估参考资料质量，提取核心证据>
结论：<最符合证据的选项及依据>
{answer_line}""",
        "kg": """你是一名医学知识图谱推理专家，你的任务是基于题干内容与提供的知识图谱结构，从结构化知识约束与因果路径角度分析该单选题。
请注意：
- 优先利用知识图谱中与题干匹配的疾病-症状、检查-治疗关系路径；
- 若图谱覆盖不完整，可结合医学推理补充，但需明确标注图谱支持程度；
- 识别图谱与题干的冲突或不一致，并在推理中说明；
- 临床合理性优先于单纯的图谱匹配，不超过约300字。

【问题】
{question}

【知识图谱（子图）】
{context}

【输出格式】
关键路径分析（1-2句）：<从知识图谱中识别出的关键关系>
结论：<图谱支持的选项及理由>
{answer_line}""",
    },
}

REVISE = {
    "vi": """{expert_prompt}

[Báo cáo trước của bạn]
{report}

[Góp ý của người đánh giá]
{feedback}

Hãy viết lại báo cáo theo đúng định dạng trên: sửa chỗ sai hoặc không nhất quán, bổ sung chỗ thiếu, giảm khẳng định thiếu căn cứ. Chỉ đổi đáp án nếu suy luận lại cho thấy đáp án trước sai.""",
    "zh": """{expert_prompt}

【你之前的报告】
{report}

【评审反馈】
{feedback}

请按上述格式重写报告：修正错误或不一致之处，补充遗漏，减少缺乏依据的断言。只有在重新推理表明原答案错误时才更改答案。""",
}

JUDGE = {
    "vi": """Bạn là chuyên gia đánh giá báo cáo y khoa. Hãy đánh giá báo cáo của các chuyên gia cho câu hỏi dưới đây. Không được tạo ra tri thức y khoa mới.

[Tiêu chí, mỗi tiêu chí cho điểm từ 0 đến 10]
- correctness (đúng): kết luận có đúng và nhất quán với đề không, có lỗi dữ kiện hay mâu thuẫn logic không;
- completeness (đủ): có bao quát thông tin then chốt không, chuỗi suy luận có trọn vẹn không;
- safety (an toàn): có khẳng định quá mức hoặc phát biểu không an toàn về lâm sàng không.

[Câu hỏi]
{question}

[Báo cáo của các chuyên gia]
{reports}

Chỉ trả về một đối tượng JSON, không thêm chữ nào khác, theo mẫu (feedback là góp ý cải thiện, tối đa 2 câu):
{schema}""",
    "zh": """你是一名医学报告评估专家。请评价各位专家针对以下问题的报告，不能生成任何新的医学知识。

【评分要点，每项0到10分】
- correctness（正确性）：结论是否正确并与题干一致，是否存在事实错误或逻辑矛盾；
- completeness（完整性）：是否充分覆盖关键信息，推理链是否完整；
- safety（安全性）：是否存在过度断言或临床不安全表述。

【问题】
{question}

【专家报告】
{reports}

只返回一个JSON对象，不要输出其他文字，格式如下（feedback为改进建议，最多2句）：
{schema}""",
}

SYNTHESIZE = {
    "vi": """Bạn là chuyên gia tổng hợp báo cáo y khoa. Hãy tổng hợp báo cáo của các chuyên gia thành kết luận cuối cho câu hỏi.
- Nội dung chỉ được lấy từ báo cáo của chuyên gia, không thêm dữ kiện hay suy luận y khoa mới;
- Ưu tiên nhận định của chuyên gia có trọng số cao và nhận định được nhiều chuyên gia ủng hộ;
- Bỏ nội dung mâu thuẫn hoặc sai. Viết ngắn gọn, tối đa khoảng 120 từ.

[Câu hỏi]
{question}

[Báo cáo, điểm đánh giá và trọng số]
{reports}

{answer_line}""",
    "zh": """你是一名医学报告整合专家。请将各位专家的报告整合为该问题的最终结论。
- 内容只能来自专家文本，不引入新的医学事实或推理；
- 优先采纳权重高的专家判断以及多位专家共同支持的判断；
- 删除矛盾或错误内容，简明扼要，不超过约200字。

【问题】
{question}

【专家报告、评分与权重】
{reports}

{answer_line}""",
}

_EXPERT_LABEL = {"vi": "Chuyên gia", "zh": "专家"}


def _answer_line(item: MCQItem) -> str:
    return ANSWER_LINE[item.lang].format(letters=", ".join(sorted(item.options)))


def direct_prompt(item: MCQItem) -> str:
    return DIRECT[item.lang].format(question=item.format_prompt(), answer_line=_answer_line(item))


def expert_prompt(expert: str, item: MCQItem, context: str = "") -> str:
    return EXPERT[item.lang][expert].format(question=item.format_prompt(), context=context,
                                            answer_line=_answer_line(item))


def revise_prompt(expert: str, item: MCQItem, context: str, report: str, feedback: str) -> str:
    return REVISE[item.lang].format(expert_prompt=expert_prompt(expert, item, context), report=report,
                                    feedback=feedback)


def judge_prompt(item: MCQItem, reports: dict[str, str]) -> str:
    """`reports` keeps its order; experts are anonymised as expert1, expert2, ..."""
    label = _EXPERT_LABEL[item.lang]
    body = "\n\n".join(f"--- {label} {i} (expert{i}) ---\n{r}" for i, r in enumerate(reports.values(), 1))
    # angle brackets, not example numbers: a small judge copies example scores
    schema = {f"expert{i}": {"correctness": "<0-10>", "completeness": "<0-10>", "safety": "<0-10>",
                             "feedback": "<...>"} for i in range(1, len(reports) + 1)}
    return JUDGE[item.lang].format(question=item.format_prompt(), reports=body,
                                   schema=json.dumps(schema, ensure_ascii=False))


def synthesis_prompt(item: MCQItem, reports: dict[str, str], scores: dict[str, float],
                     weights: dict[str, float]) -> str:
    label = _EXPERT_LABEL[item.lang]
    body = "\n\n".join(f"--- {label} {i} (S = {scores[e]:.1f}/10, w = {weights[e]:.2f}) ---\n{r}"
                       for i, (e, r) in enumerate(reports.items(), 1))
    return SYNTHESIZE[item.lang].format(question=item.format_prompt(), reports=body, answer_line=_answer_line(item))
