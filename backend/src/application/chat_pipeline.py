import time
import logging
from typing import Optional

from src.intent.router import IntentRouter
from src.retrieval.pipeline.retrieval_pipeline import RetrievalPipeline
from src.context.assembler import ContextAssembler
from src.generation.generator import AnswerGenerator
from .schemas import ApplicationResult

logger = logging.getLogger(__name__)

class ChatPipeline:
    """Orchestrates the entire chat flow: Intent -> Retrieval -> Context -> Generation"""
    
    def __init__(
        self,
        intent_router: IntentRouter,
        retrieval_pipeline: RetrievalPipeline,
        context_assembler: ContextAssembler,
        answer_generator: AnswerGenerator
    ):
        self.intent_router = intent_router
        self.retrieval_pipeline = retrieval_pipeline
        self.context_assembler = context_assembler
        self.answer_generator = answer_generator

    def handle_query(self, query: str) -> ApplicationResult:
        start_time = time.perf_counter()
        
        # 1. Intent Routing
        intent_result = self.intent_router.route(query)
        
        retrieval_result = None
        context_result = None
        
        # 2. Routing Logic
        if intent_result.intent == "HANDBOOK_RELATED":
            # Handbook branch
            try:
                retrieval_result = self.retrieval_pipeline.retrieve(query)
                context_result = self.context_assembler.assemble(retrieval_result)
                generation_result = self.answer_generator.generate_rag(query, context_result)
            except Exception as e:
                raise
                
        elif intent_result.intent == "GENERAL":
            # General branch
            generation_result = self.answer_generator.generate_direct(query)
            
        else: 
            # Ambiguous branch
            generation_result = self.answer_generator.clarify()
            
        total_latency = (time.perf_counter() - start_time) * 1000.0
        
        return ApplicationResult(
            query=query,
            intent=intent_result,
            retrieval=retrieval_result,
            context=context_result,
            generation=generation_result,
            total_latency_ms=total_latency
        )
