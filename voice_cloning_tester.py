from services.video_generator import VideoGenerator

def test_voice_cloning():
    """Test voice cloning with different characters"""
    
    print("🎤 Initializing Video Generator with Voice Cloning...")
    generator = VideoGenerator()
    
    # Test 2: Michael voice
    print("\n🎬 Test 2: Michael voice...")
    try:
        video_path = generator.generate_reel(
            text="I am not a super stitious, I am a little stitious",
            video_theme="minecraft",
            voice_profile="michael"
        )
        print(f"✅ SUCCESS! Video saved to: {video_path}\n")
    except Exception as e:
        print(f"❌ ERROR: {e}\n")
    
    # Test 3: Dwight voice
    print("\n🎬 Test 3: Dwight voice...")
    try:
        video_path = generator.generate_reel(
            text="Bears, beets, Battlestar Galactica. Identity theft is not a joke, Jim!",
            video_theme="surfers",
            voice_profile="dwight"
        )
        print(f"✅ SUCCESS! Video saved to: {video_path}\n")
    except Exception as e:
        print(f"❌ ERROR: {e}\n")
    
    # Test 4: Jim voice
    print("\n🎬 Test 4: Jim voice...")
    try:
        video_path = generator.generate_reel(
            text="I'm just saying, Dwight is a little intense sometimes.",
            video_theme="minecraft",
            voice_profile="jim"
        )
        print(f"✅ SUCCESS! Video saved to: {video_path}\n")
    except Exception as e:
        print(f"❌ ERROR: {e}\n")
    
    # Test 5: Pam voice
    # print("\n🎬 Test 5: Pam voice...")
    # try:
    #     video_path = generator.generate_reel(
    #         text="I think we should all just get along and be nice to each other.",
    #         video_theme="surfers",
    #         voice_profile="pam"
    #     )
    #     print(f"✅ SUCCESS! Video saved to: {video_path}\n")
    # except Exception as e:
    #     print(f"❌ ERROR: {e}\n")
    
    # Test 6: Creed voice
    print("\n🎬 Test 6: Creed voice...")
    try:
        video_path = generator.generate_reel(
            text="I've been involved in a number of cults, both as a leader and a follower.",
            video_theme="minecraft",
            voice_profile="creed"
        )
        print(f"✅ SUCCESS! Video saved to: {video_path}\n")
    except Exception as e:
        print(f"❌ ERROR: {e}\n")
    
    print("\n🎉 Voice cloning tests complete!")

if __name__ == "__main__":
    test_voice_cloning()
