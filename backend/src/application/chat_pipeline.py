import time
import logging
from typing import List, Optional

from src.query_understanding.processor import QueryUnderstandingProcessor
from src.query_understanding.schemas import QueryUnderstandingInput
from src.conversation.conversation_repository import ConversationRepository
from src.conversation.history import trim_history
from src.conversation.schemas import Source
from src.retrieval.pipeline.retrieval_pipeline import RetrievalPipeline
from src.context.assembler import ContextAssembler
from src.context.schemas import AssembledContext
from src.generation.generator import AnswerGenerator
from src.generation.schemas import GenerationResult
from .schemas import ApplicationResult

logger = logging.getLogger(__name__)

# Các status mà AMBIGUOUS thật sự do câu hỏi (hoặc cấu hình), không phải do dịch vụ LLM lỗi.
_CLARIFIABLE_STATUSES = {"success", "low_confidence_fallback", "disabled", "validation_error"}

class ChatPipeline:
    """Orchestrates the entire chat flow: History -> Query Understanding -> Retrieval -> Context -> Generation"""
    
    def __init__(
        self,
        query_understanding_processor: QueryUnderstandingProcessor,
        conversation_repository: ConversationRepository,
        retrieval_pipeline: RetrievalPipeline,
        context_assembler: ContextAssembler,
        answer_generator: AnswerGenerator
    ):
        self.qu_processor = query_understanding_processor
        self.conv_repo = conversation_repository
        self.retrieval_pipeline = retrieval_pipeline
        self.context_assembler = context_assembler
        self.answer_generator = answer_generator

    def handle_query(self, query: str, conversation_id: str, owner_id: str) -> ApplicationResult:
        start_time = time.perf_counter()
        
        # 1. Đọc lịch sử hội thoại có giới hạn
        history = self.conv_repo.get_recent_messages(
            conversation_id, 
            limit=self.qu_processor.config.history_max_messages, 
            owner_id=owner_id
        )
        if history is None:
            raise ValueError(f"Cuộc hội thoại {conversation_id} không tồn tại hoặc không có quyền truy cập")
        
        # Lưu câu hỏi người dùng ngay lập tức để không làm mất nếu các bước sau gặp lỗi
        self.conv_repo.append_message(conversation_id, "user", query, owner_id)
        
        # 2. Thấu hiểu truy vấn (Viết lại + Phân loại ý định)
        qu_input = QueryUnderstandingInput(current_query=query, history=history)
        qu_result = self.qu_processor.process(qu_input)
        
        retrieval_result = None
        context_result = None
        
        # 3. Định tuyến theo ý định
        if qu_result.intent == "HANDBOOK_RELATED":
            # Nhánh Sổ tay Sinh viên
            retrieval_result = self.retrieval_pipeline.retrieve(qu_result.rewritten_query)
            context_result = self.context_assembler.assemble(retrieval_result)
            generation_result = self.answer_generator.generate_rag(qu_result.rewritten_query, context_result)
                
        elif qu_result.intent == "GENERAL":
            # Nhánh câu hỏi tổng quát
            generation_result = self.answer_generator.generate_direct(
                qu_result.rewritten_query, trim_history(history, self.qu_processor.config.history_max_chars)
            )
            
        elif qu_result.status not in _CLARIFIABLE_STATUSES:
            # Dịch vụ lỗi: báo lỗi, không yêu cầu người dùng diễn đạt lại một câu hỏi vốn đã rõ
            generation_result = self.answer_generator.failure(qu_result.status)

        else:
            # Nhánh câu hỏi mơ hồ (làm rõ)
            generation_result = self.answer_generator.clarify()
            
        # 4. Lưu câu trả lời của trợ lý kèm nguồn, để đọc lại lịch sử vẫn thấy nguồn
        sources = self._sources_of(context_result, generation_result)
        if generation_result and generation_result.answer:
            self.conv_repo.append_message(
                conversation_id, "assistant", generation_result.answer, owner_id, sources=sources
            )
            
        total_latency = (time.perf_counter() - start_time) * 1000.0
        
        return ApplicationResult(
            conversation_id=conversation_id,
            original_query=query,
            query_understanding=qu_result,
            retrieval=retrieval_result,
            context=context_result,
            generation=generation_result,
            total_latency_ms=total_latency,
            sources=sources
        )

    def _sources_of(self, context: Optional[AssembledContext], generation: GenerationResult) -> List[Source]:
        """Mỗi đoạn câu trả lời đã dùng là một nguồn. LLM không khai đoạn nào đã dùng thì lấy mọi đoạn trong ngữ cảnh."""
        index = self.context_assembler.hierarchy_index
        if context is None or generation.status != "success" or index is None:
            return []
        # Prompt đặt câu này trong ngoặc kép nên LLM đôi khi chép luôn cả dấu ngoặc.
        if generation.answer.strip(' \n"') == self.answer_generator.config.no_info_answer:
            return []
        cited = generation.cited_blocks
        if cited is None:
            cited = range(1, len(context.blocks) + 1)
        sources: List[Source] = []
        for number in cited:
            block = context.blocks[number - 1] if 0 < number <= len(context.blocks) else []
            entries = list(filter(None, map(index.get_entry, block)))
            if not entries:
                continue
            clauses = {entry.clause for entry in entries}
            source = Source(
                title=entries[0].doc_title,
                article=entries[0].article,
                clause=clauses.pop() if len(clauses) == 1 else None,
                pages=sorted({page for entry in entries for page in entry.page_numbers}),
            )
            if source not in sources:
                sources.append(source)
        return sources
