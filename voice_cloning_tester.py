import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

ref_audio_base = "./public/media/voices/"
voices = ['creed', 'dwight', 'jim', 'michael']

ref_texts = [
    """
    I'm not offended by homosexuality. In the '60s I made love to many, many women, often outdoors, in the mud and the rain, and it's possible a man slipped in. There would be no way of knowing. I’m 30. Well, in November I’ll be 30. That is Northern Lights, Cannabis Indica. Just pretend like we’re talking until the cops leave. Oh, you’re paying way too much for worms, man. Who’s your worm guy? So hey, I want to set you up with my daughter. Listen, I’ve got the answer. You declare bankruptcy, all your problems go away. Creed Bratton has never declared bankruptcy. When Creed Bratton gets in trouble, he transfers his debt to William Charles Schneider. I want to do a cartwheel. But real casual-like. Not enough to make a big deal out of it, but I know everybody saw it. Just one stunning, gorgeous cartwheel. I’m having a little trouble motivating. No, if you do that, I’m going to do that. If you do that, I’m going to do that. If you do this, I’m going to do that. When Pam gets Michael’s old chair, I get Pam’s old chair. Then I’ll have two chairs. Only one to go. I’ve been involved in a number of cults, both as a leader and a follower. You have more fun as a follower, but you make more money as a leader. It’s a real shame about Ed, huh? Drunk as a skunk, he was flying down Route 6. He slides under an 18-wheeler. Pop! It snaps right off.
    """,
    """
    What is my perfect crime? I break into Tiffany's at midnight. Do I go for the vault? No, I go for the chandelier. It's priceless. As I'm taking it down, a woman catches me. She tells me to stop. It's her father's business. She's Tiffany. I say no. We make love all night. In the morning, the cops come and I escape in one of their uniforms. I tell her to meet me in Mexico, but I go to Canada. I don't trust her. Besides, I like the cold. Thirty years later, I get a postcard. I have a son and he's the chief of police. This is where the story gets interesting. I tell Tiffany to meet me in Paris by the Trocadéro. She's been waiting for me all these years. She's never taken another lover. I don't care. I don't show up. I go to Berlin. That's where I stash the chandelier.
    """,
    """
    I’m in an office relationship. It’s special. Um, she’s nice, she’s shy... she’s actually here if you want to meet her. One second... Oh my god, put on a shirt! Put—I told you that you’d be on camera. I’m sorry, she’s European. No, I told you that you’d be on camera! So this year, for the first time ever, I got Pam in Secret Santa. And I got her this teapot, which I know she really wanted so she can make tea at her desk. But I’m also going to stuff it with some inside jokes. Like, this is my high school yearbook photo. She saw it at the party and it really makes her laugh—not sure why. Um, what else? Oh, this is a hot sauce packet. She put this on a hot dog a couple of years ago because she thought it was ketchup, and... it was really funny, so I kept the other two. This would take a little too long to explain, so I won't. And this is a card. Because Christmas is the time to tell people how you feel.
    """,
    """
    Sometimes I'll start a sentence and I don't even know where it's going. I just hope I find it along the way. Like an improv conversation. An improversation. I told Dwight that there is honor in losing, which as we all know is completely ridiculous. But there is, however, honor in making a loser feel better, which is what I just did for Dwight. Would I rather be feared or loved? Um, easy. Both. I want people to be afraid of how much they love me. My name is Michael Scott. Webster’s Dictionary defines 'wedding' as 'the fusing of two metals with a hot torch.' Well, you know something? I think you guys are two metals. Gold metals. Why I’m taking responsibility? And it is up to me to get rid of the curse that hit Meredith with my car. I’m not superstitious, but I am a little stitious. David, here it is. My philosophy is basically this. And this is something that I live by, and I always have, and I always will: Don't ever, for any reason, do anything to anyone, for any reason, ever, no matter what, no matter where, or who, or who you are with, or where you are going, or where you've been... ever... for any reason... I feel like all my kids grew up, and then they married each other. It’s every parent’s dream. Dwight betrayed me once before, so this is his strike two. You know what they say: fool me once, strike one. But fool me twice... strike three. I love babies. I think they are beautiful in all sorts of different ways. I try to pick up and hold a baby every day if possible because it nourishes me. It feeds my soul. Babies are drawn to me, and I think it’s because they see me as one of them—but cooler and with my life put together a little. If a baby were president, there would be no taxes, there would be no war, there would be no government, and... things could get terrible. It actually probably would be a better screenplay idea than a serious suggestion. Nobody should have to go to work thinking, 'Oh, this is the place that I might die today.' That's what a hospital is for. An office is for not dying. Unbelievable. I do the nicest thing that anyone’s ever done for these people and they freak out. Well, Happy Birthday, Jesus. Sorry your party’s so lame. When I said before that I was King of Forwards, you’ve got to understand that I don’t come up with this stuff. I just forward it along. You wouldn’t arrest a guy who’s just delivering drugs! No, I am not going to be proposed to in the break room. That is not going to be our story. Mm-mm. Should’ve burned this place down when I had the chance. Is there a God? If not, what are all these churches for? And who is Jesus's dad? Guess what? I have flaws. What are they? Oh, I don't know. I sing in the shower. Sometimes I spend too much time volunteering. Occasionally I'll hit somebody with my car. So sue me. No, don't sue me. That is t`he opposite of the point that I am trying to make.
    """
]

sample_texts = [
    "That is really good timing that its Halloween",
    "Bears, Beets, Battlestar Galactica",
    "Tomorrow at lunch I can tell you what a great boss you turned out to be",
    "Thats what she said"
]

for i in range(4):
    wavs, sr = model.generate_voice_clone(
        text = sample_texts[i],
        language='English',
        ref_audio=ref_audio_base + voices[i] + ".wav",
        ref_text=ref_texts[i]
    )
    sf.write(f"clones/voice_clone_{voices[i]}.wav", wavs[0], sr)
    print(f"Wrote voice_clone_{voices[i]}.wav")