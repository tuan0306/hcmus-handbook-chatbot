import time
import logging

from src.query_understanding.processor import QueryUnderstandingProcessor
from src.query_understanding.schemas import QueryUnderstandingInput
from src.conversation.repository import ConversationRepository
from src.retrieval.pipeline.retrieval_pipeline import RetrievalPipeline
from src.context.assembler import ContextAssembler
from src.generation.generator import AnswerGenerator
from .schemas import ApplicationResult

logger = logging.getLogger(__name__)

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
        
        # 1. Fetch History
        history = self.conv_repo.get_recent_messages(
            conversation_id, 
            limit=self.qu_processor.config.history_max_messages, 
            owner_id=owner_id
        )
        
        # Save user message immediately to not lose it if downstream fails
        self.conv_repo.append_message(conversation_id, "user", query, owner_id)
        
        # 2. Query Understanding (Rewrite + Intent)
        qu_input = QueryUnderstandingInput(current_query=query, history=history)
        qu_result = self.qu_processor.process(qu_input)
        
        retrieval_result = None
        context_result = None
        
        # 3. Routing Logic
        if qu_result.intent == "HANDBOOK_RELATED":
            # Handbook branch
            retrieval_result = self.retrieval_pipeline.retrieve(qu_result.rewritten_query)
            context_result = self.context_assembler.assemble(retrieval_result)
            generation_result = self.answer_generator.generate_rag(qu_result.rewritten_query, context_result)
                
        elif qu_result.intent == "GENERAL":
            # General branch
            generation_result = self.answer_generator.generate_direct(qu_result.rewritten_query)
            
        else: 
            # Ambiguous branch
            generation_result = self.answer_generator.clarify()
            
        # 4. Save Assistant Answer
        if generation_result and generation_result.answer:
            self.conv_repo.append_message(conversation_id, "assistant", generation_result.answer, owner_id)
            
        total_latency = (time.perf_counter() - start_time) * 1000.0
        
        return ApplicationResult(
            conversation_id=conversation_id,
            original_query=query,
            query_understanding=qu_result,
            retrieval=retrieval_result,
            context=context_result,
            generation=generation_result,
            total_latency_ms=total_latency
        )
