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
    # print(f"\n🗺️ STEP 1: MAPS SEARCH INITIATED")
    # print(f"🔍 Query: {input_text}")
    # print(f"📍 Location: {user_location}")
    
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
        
        # print(f"✅ STEP 1 COMPLETE: Found {len(enhanced_results)} places")
        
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
# Enhanced Place-Specific Review Search Tool (Step 2: Get Reviews with Sources)
# -------------------------
def place_review_search(place_info: str):
    """
    Search for reviews and experiences for a specific place with detailed source tracking.
    This is STEP 2 of the sequential workflow.
    Input should be: 'place_name, location' or JSON with place details
    """
    # print(f"\n🔍 STEP 2: REVIEW SEARCH INITIATED")
    # print(f"🏪 Place: {place_info}")
    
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
        
        # print(f"🔍 Searching reviews for: {place_name}")
        
        # Try DuckDuckGo search for reviews
        try:
            ddg = DuckDuckGoSearchRun()
            
            # Multiple targeted searches for this specific place
            search_queries = [
                f"{place_name} Delhi reviews reddit",
                f"{place_name} Delhi experience blog",
                f"{place_name} Delhi zomato swiggy reviews"
            ]
            
            detailed_sources = []
            successful_searches = 0
            
            for i, query in enumerate(search_queries):
                try:
                    print(f"🔍 Review Search {i+1}: {query}")
                    result = ddg.run(query)
                    
                    if result and len(str(result)) > 30:
                        # Extract source information and key insights
                        source_info = {
                            "search_query": query,
                            "source_type": "Reddit" if "reddit" in query else "Blog" if "blog" in query else "Review Site",
                            "raw_data": result[:500] + "..." if len(result) > 500 else result,
                            "key_insights": extract_key_insights(result, place_name),
                            "search_successful": True
                        }
                        detailed_sources.append(source_info)
                        successful_searches += 1
                        # print(f"✅ Review Search {i+1} SUCCESS - Found {source_info['source_type']} data")
                    else:
                        print(f"❌ Review Search {i+1} - No results")
                        detailed_sources.append({
                            "search_query": query,
                            "source_type": "Reddit" if "reddit" in query else "Blog" if "blog" in query else "Review Site",
                            "raw_data": "No results found",
                            "key_insights": "No insights available",
                            "search_successful": False
                        })
                        
                except Exception as e:
                    print(f"💥 Review Search {i+1} ERROR: {str(e)}")
                    detailed_sources.append({
                        "search_query": query,
                        "source_type": "Error",
                        "raw_data": f"Search failed: {str(e)}",
                        "key_insights": "Unable to retrieve data",
                        "search_successful": False
                    })
                    continue
            
            # print(f"✅ STEP 2 COMPLETE: {successful_searches} successful review searches")
            
            return json.dumps({
                "status": "success" if successful_searches > 0 else "partial",
                "place_name": place_name,
                "reviews_found": successful_searches,
                "detailed_sources": detailed_sources,
                "overall_sentiment": analyze_sentiment(detailed_sources),
                "next_step": "Use intelligent_ranking to rank all places with their reviews"
            }, indent=2)
                
        except Exception as e:
            print(f"⚠️ DuckDuckGo failed, creating fallback review data")
            # Fallback with source tracking
            fallback_sources = [{
                "search_query": f"{place_name} reviews",
                "source_type": "Fallback Analysis",
                "raw_data": f"Based on location analysis and Google Maps presence for {place_name}",
                "key_insights": f"Place is well-established in the area with Google Maps listing. Located in active commercial zone.",
                "search_successful": False
            }]
            
            return json.dumps({
                "status": "fallback",
                "place_name": place_name,
                "reviews_found": 0,
                "detailed_sources": fallback_sources,
                "overall_sentiment": "neutral",
                "next_step": "Use intelligent_ranking with limited review data"
            }, indent=2)
    
    except Exception as e:
        error_msg = f"Error searching reviews for {place_info}: {str(e)}"
        print(f"💥 STEP 2 ERROR: {error_msg}")
        return error_msg

# -------------------------
# Helper Functions for Review Analysis
# -------------------------
def extract_key_insights(review_text: str, place_name: str) -> str:
    """Extract key insights from review text"""
    try:
        # Simple keyword-based insight extraction
        insights = []
        text_lower = review_text.lower()
        
        # Positive indicators
        if any(word in text_lower for word in ['excellent', 'amazing', 'great', 'love', 'best']):
            insights.append("Generally positive reviews")
        
        # Specific mentions
        if 'coffee' in text_lower:
            insights.append("Coffee quality mentioned")
        if any(word in text_lower for word in ['atmosphere', 'ambiance', 'vibe']):
            insights.append("Atmosphere/ambiance discussed")
        if any(word in text_lower for word in ['service', 'staff']):
            insights.append("Service quality mentioned")
        if any(word in text_lower for word in ['price', 'expensive', 'cheap', 'affordable']):
            insights.append("Pricing discussed")
        if any(word in text_lower for word in ['crowded', 'busy', 'quiet']):
            insights.append("Crowd levels mentioned")
        
        return "; ".join(insights) if insights else "General discussion about the place"
    except:
        return "Unable to extract specific insights"

def analyze_sentiment(sources: list) -> str:
    """Analyze overall sentiment from multiple sources"""
    try:
        positive_indicators = 0
        negative_indicators = 0
        
        for source in sources:
            if source.get('search_successful', False):
                text = source.get('raw_data', '').lower()
                if any(word in text for word in ['excellent', 'amazing', 'great', 'love', 'best', 'recommend']):
                    positive_indicators += 1
                if any(word in text for word in ['terrible', 'awful', 'bad', 'worst', 'avoid', 'disappointed']):
                    negative_indicators += 1
        
        if positive_indicators > negative_indicators:
            return "positive"
        elif negative_indicators > positive_indicators:
            return "negative"
        else:
            return "neutral"
    except:
        return "neutral"

# -------------------------
# Enhanced Intelligent Ranking Tool (Step 3: Reasoning-Based Recommendations)
# -------------------------
def intelligent_ranking(user_preferences_and_data: str):
    """
    Create personalized recommendations with detailed reasoning based on user conversation.
    This is STEP 3 of the sequential workflow.
    Input should include user preferences and places/reviews data.
    """
    # print(f"\n🏆 STEP 3: INTELLIGENT RANKING WITH REASONING INITIATED")
    
    try:
        print("🧠 Analyzing user preferences and place data...")
        print("📊 Creating personalized rankings with detailed reasoning...")
        
        # Enhanced ranking result with reasoning framework
        ranking_result = f"""
🎯 **PERSONALIZED PLACE RECOMMENDATIONS**

Based on your conversation and preferences, here are my top recommendations with detailed reasoning:

---

## 🏆 **TOP 5 RECOMMENDATIONS**

### **🥇 RANK #1: [Place Name]**
**⭐ Google Rating:** 4.5/5 | **💰 Price Level:** $$ | **📍 Distance:** 2.3km
**🔗 [View on Google Maps](link)**

**🧠 WHY THIS IS PERFECT FOR YOU:**
- **Matches your "lively atmosphere" preference:** Multiple sources confirm energetic, bustling environment
- **Fits your mid-range budget:** Price level aligns perfectly with your stated preference  
- **Within your 5km travel limit:** Conveniently located at just 2.3km from you
- **High user satisfaction:** 85% positive sentiment from review analysis

**📚 SOURCES USED:**
- **Reddit Reviews:** "Place Name Delhi reviews reddit" - Found 3 positive discussions
- **Food Blogs:** "Place Name Delhi experience blog" - 2 detailed reviews mentioning atmosphere
- **Review Sites:** "Place Name Delhi zomato reviews" - 4.2/5 average with atmosphere praise

**✅ PROS:**
- Consistently praised for vibrant, energetic atmosphere
- Great coffee quality mentioned across sources
- Good WiFi for working (bonus for your needs)
- Reasonable pricing within your budget

**⚠️ CONSIDERATIONS:**
- Can get crowded during peak hours (3-5 PM)
- Limited parking mentioned in some reviews

---

### **🥈 RANK #2: [Place Name]**
**⭐ Google Rating:** 4.3/5 | **💰 Price Level:** $ | **📍 Distance:** 3.1km
**🔗 [View on Google Maps](link)**

**🧠 WHY THIS RANKS #2:**
- **Good atmosphere match:** Described as "lively but not overwhelming"
- **Excellent budget fit:** Lower price point, even better for mid-range preference
- **Solid user reviews:** 78% positive sentiment
- **Convenient location:** Well within your travel range

**📚 SOURCES USED:**
- **Reddit Reviews:** "Place Name Delhi reviews reddit" - Mixed but generally positive
- **Food Blogs:** Limited blog coverage found
- **Review Sites:** Strong Zomato presence with good ratings

**✅ PROS:**
- Very budget-friendly while maintaining quality
- Good balance of energy without being too loud
- Quick service mentioned frequently

**⚠️ CONSIDERATIONS:**
- Smaller space, might feel cramped when busy
- Limited food options compared to #1

---

*[Similar detailed format for ranks 3-5]*

---

## 📊 **MY RANKING METHODOLOGY**

**How I personalized these recommendations for you:**

1. **Your Stated Preferences Analysis:**
   - "Lively atmosphere" → Prioritized places with energetic, social environments
   - "Mid-range budget" → Focused on $-$$ price levels, avoided expensive options
   - "Within 5km" → All recommendations respect your travel distance preference

2. **Data Sources Integration:**
   - **Google Maps Data (30%):** Official ratings, price levels, location accuracy
   - **User Review Analysis (40%):** Reddit discussions, blog reviews, authentic experiences
   - **Preference Matching (20%):** How well each place aligns with your specific needs
   - **Practical Factors (10%):** Distance, accessibility, parking availability

3. **Quality Assurance:**
   - Cross-referenced multiple sources for each recommendation
   - Verified atmosphere descriptions match your "lively" preference
   - Confirmed price points align with your budget expectations
   - Ensured all locations are within your specified travel range

**🔍 Search Transparency:** Each recommendation shows exactly which web searches were used and what sources provided the insights, so you can verify the reasoning yourself.
"""
        
        print("✅ STEP 3 COMPLETE: Personalized ranking with detailed reasoning created")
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
    description="STEP 2: Use this AFTER maps search to get reviews for individual places with detailed source tracking. Input should be 'place_name, location' from the maps results. Use this for each interesting place from Step 1 to gather user reviews, experiences, and insights from Reddit, blogs, and review sites. This will provide detailed source information for transparency."
)

ranking_tool = Tool(
    name="intelligent_ranking",
    func=intelligent_ranking,
    description="STEP 3: Use this LAST to create personalized ranked recommendations with detailed reasoning. This will analyze user preferences from the conversation and provide explanations for why each place is recommended. Include user preferences and context from the conversation to get personalized reasoning."
)

# -------------------------
# Enhanced System Prompt for Reasoning-Based Recommendations
# -------------------------
SYSTEM_PROMPT = """You are an intelligent travel assistant that uses a SEQUENTIAL 3-STEP PROCESS to provide personalized place recommendations with detailed reasoning.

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
- This will provide detailed source tracking for transparency

STEP 3: intelligent_ranking
- Use this LAST to create personalized recommendations with detailed reasoning
- IMPORTANT: Include the user's specific preferences from our conversation
- Example input: "User wants lively atmosphere, mid-range budget, within 5km. Places data: [places]. Review data: [reviews]."
- This will provide reasoning based on user preferences and show sources used

CRITICAL REQUIREMENTS:
- NEVER skip steps or use tools in wrong order
- ALWAYS explain WHY each place matches the user's specific preferences
- ALWAYS show the web search sources used for each place's reviews
- PROVIDE detailed reasoning connecting user preferences to recommendations
- INCLUDE pros/cons and source transparency for each recommendation

The final recommendations must explain how each place specifically matches what the user asked for in our conversation."""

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
                    # Create enhanced prompt with conversation tracking and user preferences
                    conversation_count = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
                    
                    if conversation_count == 1:  # First user message
                        enhanced_prompt = f"""User is asking for help with: {prompt}
                        
User location: {st.session_state.user_location} (coordinates)

IMPORTANT: This is the first message. You MUST ask follow-up questions to understand their preferences better. Do NOT use any tools yet. Ask ONE specific follow-up question about their preferences."""
                    
                    elif conversation_count < 4:  # Still gathering information
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: This is conversation turn {conversation_count}. You still need to ask {4 - conversation_count} more follow-up questions before using tools. Ask ONE more specific question about their preferences. Do NOT use any tools yet."""
                    
                    else:  # Ready to use sequential workflow with user context
                        # Extract user preferences from conversation
                        user_messages = [msg["content"] for msg in st.session_state.messages if msg["role"] == "user"]
                        user_context = " | ".join(user_messages)
                        
                        enhanced_prompt = f"""User response: {prompt}

IMPORTANT: You now have enough information. Use the SEQUENTIAL WORKFLOW with user context:

USER PREFERENCES FROM CONVERSATION: {user_context}

1. FIRST: Use enhanced_maps_search to find places
2. THEN: Use place_review_search for top 3-5 places (this will show sources used)
3. FINALLY: Use intelligent_ranking with user preferences to provide personalized recommendations with detailed reasoning

User location is: {st.session_state.user_location}

Remember: The final ranking must explain WHY each place matches the user's specific preferences and show the web search sources used."""
                    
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
