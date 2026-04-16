"""
Tools module for agent actions.

This module provides tool implementations for:
- Web search capabilities
- Mathematical operations
- Custom business logic

Design Pattern: Strategy Pattern
Each tool encapsulates a different algorithm/strategy for processing data.
Factory Pattern: ToolFactory creates appropriate tool instances.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


class BaseTool(ABC):
    """
    Abstract base class for all tools.
    
    Design Pattern: Abstract Factory Pattern
    Provides common interface for all tools with consistent behavior.
    """
    
    def __init__(self, name: str, description: str):
        """
        Initialize tool with metadata.
        
        Args:
            name: Tool identifier
            description: Tool description and purpose
        """
        self.name = name
        self.description = description
        self.__name__ = name
    
    @abstractmethod
    def invoke(self, *args, **kwargs) -> Any:
        """
        Execute the tool with given parameters.
        
        Returns:
            Result of tool execution
        """
        pass


class SearchTool(BaseTool):
    """
    DuckDuckGo web search tool.
    
    This tool enables the agent to search the web for real-time information
    using DuckDuckGo search engine.
    """
    
    def __init__(self):
        """Initialize search tool"""
        super().__init__(
            name="search_duckduckgo",
            description="Searches DuckDuckGo for the given query."
        )
        self.search_engine = None
    
    def invoke(self, query: str) -> str:
        """
        Execute web search query.
        
        Args:
            query: Search query string
            
        Returns:
            Search results as string
        """
        if self.search_engine is None:
            from langchain_community.tools import DuckDuckGoSearchRun
            self.search_engine = DuckDuckGoSearchRun()
        
        assert self.search_engine is not None, "Search engine not initialized"
        try:
            result = self.search_engine.invoke(query)
            logger.info(f"Search executed for query: {query[:50]}...")
            return result
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return f"Error during search: {str(e)}"
    
    def __call__(self, query: str) -> str:
        """Allow tool to be called as a function"""
        return self.invoke(query)


class AddTool(BaseTool):
    """
    Mathematical addition tool.
    
    This tool enables the agent to perform addition operations
    on two numeric values.
    """
    
    def __init__(self):
        """Initialize addition tool"""
        super().__init__(
            name="add",
            description="Adds a and b together"
        )
    
    def invoke(self, a: int, b: int) -> int:
        """
        Execute addition operation.
        
        Args:
            a: First number
            b: Second number
            
        Returns:
            Sum of a and b
        """
        result = a + b
        logger.info(f"Addition operation: {a} + {b} = {result}")
        return result
    
    def __call__(self, a: int, b: int) -> int:
        """Allow tool to be called as a function"""
        return self.invoke(a, b)


class MultiplyTool(BaseTool):
    """
    Mathematical multiplication tool.
    
    This tool enables the agent to perform multiplication operations
    on two numeric values.
    """
    
    def __init__(self):
        """Initialize multiplication tool"""
        super().__init__(
            name="multiply",
            description="Multiplies a and b together"
        )
    
    def invoke(self, a: int, b: int) -> int:
        """
        Execute multiplication operation.
        
        Args:
            a: First number
            b: Second number
            
        Returns:
            Product of a and b
        """
        result = a * b
        logger.info(f"Multiplication operation: {a} * {b} = {result}")
        return result
    
    def __call__(self, a: int, b: int) -> int:
        """Allow tool to be called as a function"""
        return self.invoke(a, b)


class ToolFactory:
    """
    Factory for creating tool instances.
    
    Design Pattern: Factory Pattern
    Centralizes tool creation logic and provides easy extension mechanism.
    """
    
    _tools_registry = {
        'search': SearchTool,
        'add': AddTool,
        'multiply': MultiplyTool,
    }
    
    @classmethod
    def create_tool(cls, tool_name: str) -> Optional[BaseTool]:
        """
        Create a tool instance by name.
        
        Args:
            tool_name: Name of the tool to create
            
        Returns:
            Tool instance or None if not found
        """
        tool_class = cls._tools_registry.get(tool_name)
        if tool_class:
            tool = tool_class()
            logger.info(f"Tool created: {tool_name}")
            return tool
        logger.warning(f"Tool not found: {tool_name}")
        return None
    
    @classmethod
    def get_all_tools(cls) -> list:
        """
        Get all available tool instances.
        
        Returns:
            List of all registered tool instances
        """
        tools = [tool_class() for tool_class in cls._tools_registry.values()]
        logger.info(f"Created {len(tools)} tools")
        return tools
    
    @classmethod
    def register_tool(cls, name: str, tool_class: type) -> None:
        """
        Register a new tool class.
        
        Args:
            name: Tool identifier
            tool_class: Tool class (must inherit from BaseTool)
        """
        if not issubclass(tool_class, BaseTool):
            raise TypeError("Tool class must inherit from BaseTool")
        cls._tools_registry[name] = tool_class
        logger.info(f"Tool registered: {name}")


# Convenience function to get all tools
def get_all_tools() -> list:
    """Get all available tools"""
    return ToolFactory.get_all_tools()
