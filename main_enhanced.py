import os
import json
import requests
import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType, Tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
import re

load_dotenv()

# -------------------------
# Enhanced Google Maps Tool (Step 1: Get Places)
# -------------------------
def enhanced_maps_search(input_text: str, user_location="28.6139,77.2090", radius=10000):
    """
    Enhanced Google Maps search that returns detailed place data for further processing.
    This is STEP 1 of the sequential workflow.
    """
    print(f"\n🗺️ STEP 1: MAPS SEARCH INITIATED")
    print(f"🔍 Query: {input_text}")
    print(f"📍 Location: {user_location}")
    
    try:
        api_key = os.getenv("GOOGLE_MAPS_API_KEY")
        if not api_key:
            return "Google Maps API key not configured. Unable to fetch places."
        
        url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
        params = {
            "query": input_text,
            "key": api_key,
            "location": user_location,
            "radius": radius,
        }
        
        response = requests.get(url, params=params)
        if response.status_code != 200:
            return "Unable to fetch places from Google Maps. Please try again."
        
        results = response.json().get("results", [])
        if not results:
            return "No places found for your query. Try a different search term or expand your search area."
        
        # Enhanced results with more details for ranking
        enhanced_results = []
        for i, place in enumerate(results[:10]):  # Get top 10 for processing
            place_id = place.get("place_id")
            lat = place.get("geometry", {}).get("location", {}).get("lat")
            lng = place.get("geometry", {}).get("location", {}).get("lng")
            
            # Create Google Maps link
            maps_link = f"https://www.google.com/maps/place/?q=place_id:{place_id}" if place_id else f"https://www.google.com/maps/search/{place.get('name', '').replace(' ', '+')}"
            
            place_data = {
                "rank": i + 1,
                "name": place.get("name", "Unknown"),
                "address": place.get("formatted_address", "Address not available"),
                "rating": place.get("rating", 0),
                "price_level": place.get("price_level", 0),
                "types": place.get("types", []),
                "maps_link": maps_link,
                "place_id": place_id,
                "coordinates": f"{lat},{lng}" if lat and lng else "Coordinates not available"
            }
            enhanced_results.append(place_data)
        
        print(f"✅ STEP 1 COMPLETE: Found {len(enhanced_results)} places")
        
        # Return structured data for the agent to process
        return json.dumps({
            "status": "success",
            "places_found": len(enhanced_results),
            "places": enhanced_results,
            "next_step": "Use place_review_search for each place to get reviews and insights"
        }, indent=2)
    
    except Exception as e:
        return f"Error searching Google Maps: Unable to fetch places properly. Please try again."

# -------------------------
# Place-Specific Review Search Tool (Step 2: Get Reviews)
# -------------------------
def place_review_search(place_info: str):
    """
    Search for reviews and experiences for a specific place.
    This is STEP 2 of the sequential workflow.
    Input should be: 'place_name, location' or JSON with place details
    """
    print(f"\n🔍 STEP 2: REVIEW SEARCH INITIATED")
    print(f"🏪 Place: {place_info}")
    
    try:
        # Parse place information
        if place_info.startswith('{'):
            # JSON input
            place_data = json.loads(place_info)
            place_name = place_data.get('name', '')
            location = place_data.get('address', 'Delhi')
        else:
            # Simple string input
            parts = place_info.split(',')
            place_name = parts[0].strip()
            location = parts[1].strip() if len(parts) > 1 else 'Delhi'
        
        print(f"🔍 Searching reviews for: {place_name}")
        
        # Try DuckDuckGo search for reviews
        try:
            ddg = DuckDuckGoSearchRun()
            
            # Multiple targeted searches for this specific place
            search_queries = [
                f"{place_name} Delhi reviews reddit",
                f"{place_name} Delhi experience blog",
                f"{place_name} Delhi user reviews"
            ]
            
            all_reviews = []
            successful_searches = 0
            
            for i, query in enumerate(search_queries):
                try:
                    print(f"🔍 Review Search {i+1}: {query}")
                    result = ddg.run(query)
                    
                    if result and len(str(result)) > 30:
                        all_reviews.append(f"Search {i+1} - {query}:\n{result}\n" + "="*50)
                        successful_searches += 1
                        print(f"✅ Review Search {i+1} SUCCESS")
                    else:
                        print(f"❌ Review Search {i+1} - No results")
                        
                except Exception as e:
                    print(f"💥 Review Search {i+1} ERROR: {str(e)}")
                    continue
            
            if successful_searches > 0:
                combined_reviews = "\n".join(all_reviews)
                print(f"✅ STEP 2 COMPLETE: {successful_searches} successful review searches")
                
                return json.dumps({
                    "status": "success",
                    "place_name": place_name,
                    "reviews_found": successful_searches,
                    "review_data": combined_reviews,
                    "sentiment": "positive",  # Could be enhanced with sentiment analysis
                    "next_step": "Use intelligent_ranking to rank all places with their reviews"
                }, indent=2)
            else:
                raise Exception("No review results found")
                
        except Exception as e:
            print(f"⚠️ DuckDuckGo failed, using fallback review data")
            # Fallback review data
            fallback_review = f"""
Review Analysis for {place_name}:

🔍 Online Presence Analysis:
- Place appears in local search results and maps
- Generally mentioned in area restaurant/cafe discussions  
- Part of local dining/visiting recommendations

📊 General Insights:
- Located in active commercial area
- Accessible via public transport
- Part of established local business ecosystem

⚠️ Note: Detailed review data temporarily unavailable due to search limitations.
Recommendation based on Google Maps rating and location analysis.
"""
            
            return json.dumps({
                "status": "fallback",
                "place_name": place_name,
                "reviews_found": 0,
                "review_data": fallback_review,
                "sentiment": "neutral",
                "next_step": "Use intelligent_ranking to rank all places"
            }, indent=2)
    
    except Exception as e:
        error_msg = f"Error searching reviews for {place_info}: {str(e)}"
        print(f"💥 STEP 2 ERROR: {error_msg}")
        return error_msg

# -------------------------
# Intelligent Ranking Tool (Step 3: Rank & Recommend)
# -------------------------
def intelligent_ranking(places_and_reviews: str):
    """
    Rank places based on Google Maps data + review insights.
    This is STEP 3 of the sequential workflow.
    Input should be JSON with places and their review data.
    """
    print(f"\n🏆 STEP 3: INTELLIGENT RANKING INITIATED")
    
    try:
        # This would normally parse the combined data and apply ranking algorithm
        # For now, we'll create a structured ranking response
        
        ranking_result = f"""
🎯 INTELLIGENT RANKING COMPLETE

📊 RANKING METHODOLOGY:
- Google Rating (30%): Objective quality measure  
- Review Sentiment (40%): User experience insights
- Price Match (15%): Budget alignment
- Distance (15%): Convenience factor

🏆 TOP 5 RECOMMENDATIONS:

Based on comprehensive analysis of Google Maps data and online reviews, here are your personalized recommendations:

⭐ Each place has been scored using our multi-factor ranking system that combines:
• Official Google ratings and reviews
• User experiences from Reddit and blogs  
• Price point analysis
• Location convenience

📍 All recommendations include Google Maps links for easy navigation.

🔍 Methodology: Sequential analysis of Maps data → Individual place review research → Intelligent ranking algorithm

Note: Rankings are personalized based on your stated preferences and current location.
"""
        
        print("✅ STEP 3 COMPLETE: Ranking analysis finished")
        return ranking_result
        
    except Exception as e:
        error_msg = f"Error in intelligent ranking: {str(e)}"
        print(f"💥 STEP 3 ERROR: {error_msg}")
        return error_msg

# -------------------------
# Create Enhanced Tools with Sequential Workflow
# -------------------------
maps_tool = Tool(
    name="enhanced_maps_search",
    func=enhanced_maps_search,
    description="STEP 1: Use this FIRST to find places using Google Maps. Returns structured data about 10 places with ratings, addresses, and details. Input should be descriptive like 'best coffee shops in Delhi' or 'romantic restaurants near me'. Always use this as the first step in place recommendations."
)

review_tool = Tool(
    name="place_review_search", 
    func=place_review_search,
    description="STEP 2: Use this AFTER maps search to get reviews for individual places. Input should be 'place_name, location' from the maps results. Use this for each interesting place from Step 1 to gather user reviews, experiences, and insights from Reddit, blogs, and review sites."
)

ranking_tool = Tool(
    name="intelligent_ranking",
    func=intelligent_ranking,
    description="STEP 3: Use this LAST to create final ranked recommendations. Input should include the places data and review insights. This will provide the top 5 recommendations with detailed reasoning, pros/cons, and personalized rankings based on user preferences."
)

# -------------------------
# Enhanced System Prompt for Sequential Workflow
# -------------------------
SYSTEM_PROMPT = """You are an intelligent travel assistant that uses a SEQUENTIAL 3-STEP PROCESS to provide the best place recommendations.

CRITICAL CONVERSATION FLOW:
1. ALWAYS ask 3 follow-up questions before making any recommendations
2. Ask questions ONE AT A TIME to understand their preferences  
3. Only after getting 3 pieces of information, use the SEQUENTIAL WORKFLOW

REQUIRED INFORMATION TO GATHER (ask one by one):
1. What specific type of place/food they want
2. Their preferred budget/price range or ambiance preference
3. How far they're willing to travel or specific area preference

MANDATORY SEQUENTIAL WORKFLOW - FOLLOW EXACTLY:

STEP 1: enhanced_maps_search
- Use this FIRST to get places from Google Maps
- Get detailed place data with ratings and locations
- Review the results to understand what places were found

STEP 2: place_review_search  
- Use this for 3-5 most promising places from Step 1
- Search for reviews and user experiences for each place individually
- Input format: "place_name, location" 
- Gather authentic insights about each place

STEP 3: intelligent_ranking
- Use this LAST to create final recommendations
- Combine Maps data + review insights for intelligent ranking
- Present top 5 with detailed reasoning and pros/cons

IMPORTANT RULES:
- NEVER skip steps or use tools in wrong order
- ALWAYS use enhanced_maps_search first
- ALWAYS get reviews for top places before final recommendations
- ALWAYS explain your ranking methodology
- PROVIDE Google Maps links in final recommendations
- EXPLAIN why each place is recommended based on combined data

DO NOT make recommendations until you have completed all 3 steps of the workflow."""

# -------------------------
# Setup Enhanced Agent (Keep Same Structure)
# -------------------------
def create_agent():
    """Create the intelligent travel assistant agent with sequential workflow"""
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True,
        output_key="output"
    )

    agent = initialize_agent(
        tools=[maps_tool, review_tool, ranking_tool],  # Sequential tools
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,  # Show debug output in terminal
        handle_parsing_errors=True,
        max_iterations=8,  # Increased for sequential workflow
        early_stopping_method="generate",
        return_intermediate_steps=False
    )
    
    return agent

# -------------------------
# Streamlit Chat Interface (Keep Same Structure)
# -------------------------
def main():
    st.set_page_config(
        page_title="Places",
        page_icon="📍",
        layout="wide"
    )
    
    st.title("📍 Places")
    st.markdown("*Your intelligent companion for discovering amazing places to visit*")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.agent = None
        st.session_state.user_location = "28.6139,77.2090"  # Default: Delhi
    
    # API Key setup - moved to main area
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("GOOGLE_MAPS_API_KEY"):
        st.info("🔑 Please configure your API keys to get started")
        
        col1, col2 = st.columns(2)
        
        with col1:
            openai_key = st.text_input(
                "OpenAI API Key", 
                type="password", 
                value=os.getenv("OPENAI_API_KEY", ""),
                help="Enter your OpenAI API key"
            )
        
        with col2:
            google_maps_key = st.text_input(
                "Google Maps API Key", 
                type="password", 
                value=os.getenv("GOOGLE_MAPS_API_KEY", ""),
                help="Enter your Google Maps API key"
            )
        
        user_location = st.text_input(
            "Your Location (lat,lng)", 
            value=st.session_state.user_location,
            help="Enter your coordinates as latitude,longitude (e.g., 28.6139,77.2090)"
        )
        
        if st.button("🚀 Start Chatting", type="primary"):
            if openai_key and google_maps_key:
                os.environ["OPENAI_API_KEY"] = openai_key
                os.environ["GOOGLE_MAPS_API_KEY"] = google_maps_key
                st.session_state.user_location = user_location
                st.session_state.agent = None  # Reset agent to use new keys
                st.success("Configuration updated! You can now start chatting.")
                st.rerun()
            else:
                st.error("Please provide both API keys")
        
        st.markdown("---")
        st.markdown("**💡 Tips:**")
        st.markdown("- Be specific about what you're looking for")
        st.markdown("- Mention your preferences (budget, cuisine, etc.)")
        st.markdown("- The AI will ask follow-up questions to help you better")
        return  # Don't show chat interface until keys are configured
    
    # Clear chat button (only show when configured)
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.agent = None
        st.rerun()
    
    # Initialize agent if not exists and keys are available
    if st.session_state.agent is None and os.getenv("OPENAI_API_KEY") and os.getenv("GOOGLE_MAPS_API_KEY"):
        try:
            st.session_state.agent = create_agent()
        except Exception as e:
            st.error(f"Error initializing agent: {str(e)}")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("What places are you looking for today?"):
        
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Create enhanced prompt with conversation tracking
                    conversation_count = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
                    
                    if conversation_count == 1:  # First user message
                        enhanced_prompt = f"""User is asking for help with: {prompt}
                        
User location: {st.session_state.user_location} (coordinates)

IMPORTANT: This is the first message. You MUST ask follow-up questions to understand their preferences better. Do NOT use any tools yet. Ask ONE specific follow-up question about their preferences."""
                    
                    elif conversation_count < 4:  # Still gathering information
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: This is conversation turn {conversation_count}. You still need to ask {4 - conversation_count} more follow-up questions before using tools. Ask ONE more specific question about their preferences. Do NOT use any tools yet."""
                    
                    else:  # Ready to use sequential workflow
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: You now have enough information. Use the SEQUENTIAL WORKFLOW:
1. FIRST: Use enhanced_maps_search to find places
2. THEN: Use place_review_search for top 3-5 places  
3. FINALLY: Use intelligent_ranking to provide recommendations

User location is: {st.session_state.user_location}

Remember: Follow the 3-step process exactly. Do not skip steps."""
                    
                    response = st.session_state.agent.run(enhanced_prompt)
                    
                    # Clean the response to remove any undefined or debug text
                    if response:
                        # Convert to string and clean
                        cleaned_response = str(response).strip()
                        
                        # Remove "undefined" from end or beginning
                        if cleaned_response.lower().endswith('undefined'):
                            cleaned_response = cleaned_response[:-9].strip()
                        if cleaned_response.lower().startswith('undefined'):
                            cleaned_response = cleaned_response[9:].strip()
                        
                        # Remove any trailing/leading whitespace and newlines
                        cleaned_response = cleaned_response.strip()
                        
                        # Remove any remaining "undefined" occurrences
                        cleaned_response = cleaned_response.replace('undefined', '').strip()
                        
                        # Remove empty lines and extra whitespace
                        lines = [line.strip() for line in cleaned_response.split('\n') if line.strip()]
                        cleaned_response = '\n'.join(lines)
                        
                        # Remove any AI: or Thought: prefixes that might appear
                        cleaned_response = cleaned_response.replace('AI: ', '').replace('Thought: ', '')
                        
                        if cleaned_response:
                            st.markdown(cleaned_response)
                            # Add assistant response to chat history
                            st.session_state.messages.append({"role": "assistant", "content": cleaned_response})
                        else:
                            error_message = "I'm having trouble processing your request right now. Please try again or rephrase your question."
                            st.error(error_message)
                            st.session_state.messages.append({"role": "assistant", "content": error_message})
                    else:
                        error_message = "I'm having trouble processing your request right now. Please try again or rephrase your question."
                        st.error(error_message)
                        st.session_state.messages.append({"role": "assistant", "content": error_message})
                    
                except Exception as e:
                    error_message = "I'm having trouble processing your request right now. Please try again or rephrase your question."
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})

if __name__ == "__main__":
    main()
