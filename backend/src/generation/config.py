from pydantic import BaseModel

class AnswerGeneratorConfig(BaseModel):
    enabled: bool = True
    clarification_template: str = (
        "Bạn có thể nói rõ hơn câu hỏi không? "
        "Tôi chưa xác định được bạn đang hỏi về Sổ tay Sinh viên HCMUS "
        "hay về chủ đề khác."
    )
    fallback_answer: str = (
        "Xin lỗi, hiện tôi không thể xử lý yêu cầu của bạn. Vui lòng thử lại sau."
    )
    no_info_answer: str = (
        "Tôi không tìm thấy thông tin này trong Sổ tay Sinh viên HCMUS. "
        "Bạn có thể liên hệ phòng Đào tạo để được hỗ trợ."
    )
