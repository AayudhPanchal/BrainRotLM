# Blind rating sheet: a8_framework (local)

Rate each script 1-5 in ratings.csv: **makes_sense** (simple, and does each line follow?) and **in_character** (does each line sound like the one saying it?). Do not open blind_key.json first.

## S01: Binary search (michael+dwight)

1. michael: Why can't I just use binary search on my messy contact list?
2. dwight: Binary search is a strict rulebook that only works if your data is already sorted in perfect order.
3. michael: Okay, so how does my cool screenplay Threat Level Midnight actually find people?
4. dwight: It checks the exact middle element of your current list segment.
5. michael: That sounds efficient, but how much faster is it than checking everyone?
6. dwight: Every single comparison instantly cuts your remaining search space in half.
7. michael: Wait, twenty steps? I knew that in my screenplay Threat Level Midnight!
8. dwight: Not at all. One million items? Just twenty steps.
9. michael: What does that twenty-step limit actually mean for my computer?
10. dwight: It means doubling your list only adds one or two extra steps.
11. dwight: The math grows slowly rather than doubling the work required.
12. michael: I knew this from Threat Level Midnight!

## S02: Binary search (michael+dwight)

1. dwight: False. Binary search requires data to be in strictly ascending or descending order.
2. michael: Wait, why do people say you can't use it on a random unsorted list?
3. dwight: Correct. It compares the middle element to find the target without checking everything.
4. michael: Every time you compare, you cut that whole search area in half instantly!
5. dwight: Yes. Each comparison eliminates exactly half of the remaining search space completely.
6. michael: Whoa, if I have a million items, that takes like only twenty steps?
7. dwight: This method is significantly faster than checking every item one by one.
8. dwight: Skipping the sort step will cause the algorithm to fail and return wrong results.
9. michael: Oh, I knew that all along before I wrote my screenplay Threat Level Midnight!

## S03: Binary search (michael+dwight)

1. michael: Dwight, I heard Binary Search is like magic where you just guess instantly without looking!
2. dwight: False. It's an algorithm that compares the target to the middle element of the current range.
3. dwight: False! Fact: It relies on sorted data to eliminate half the range instantly.
4. michael: So it halves the search space by discarding half the options with every step?
5. dwight: False. It discards half the possibilities because if the target is smaller or larger than the middle element.
6. michael: One billion numbers take forever? Will it find the answer in thirty steps?
7. dwight: False. Even one billion items yield an answer in only about thirty steps due to that rate.
8. michael: Oh, I thought it was O of n squared like my spreadsheet!
9. dwight: False. Steps grow logarithmically, meaning time increases incredibly slowly compared to linear growth.
10. michael: Wait, so I can't use this on any list? What if my numbers aren't in order like a disaster?
11. dwight: False. Trying binary search on an unsorted list yields incorrect results immediately.
12. michael: Wait, sorted? My whole screenplay Threat Level Midnight is just a sorted list!
13. dwight: Question: That's a hash set, not an array. Neither fits the algorithm.

## S04: Binary search (michael+dwight)

1. michael: What is 'binary search'? Sounds like a fancy way to find a file!
2. dwight: It's an algorithm that cuts the search interval in half repeatedly.
3. michael: Oh, like chopping my beet harvest? Just throw away half!
4. dwight: False! You compare the middle to decide which half keeps the target.
5. michael: Wait, so I just look at the middle? Half of Dunder Mifflin is gone!
6. dwight: Every step halves the problem. For one million items, you need only twenty.
7. michael: Twenty steps? I knew that all along! That's why my beets grow fast!
8. dwight: No, you can't use it on an unsorted list. Sort first or get wrong.
9. michael: Wait, order is essential? I've been searching my own closet for years!

## S05: How hash tables work (michael+dwight)

1. michael: I just put everything in one giant list and search through it?
2. dwight: False. An array places keys directly, skipping the search.
3. michael: How does it know which square to put each item in?
4. dwight: A hash function translates any key into a specific array index.
5. michael: What if two keys get the same index? Does it crash?
6. dwight: False. It causes a conflict where multiple values must be stored at that index, requiring a specific resolution strategy.
7. michael: If they can't share, what does the computer do then?
8. dwight: It stores multiple values at that index instead of overwriting.
9. michael: How fast exactly? Is it instant?
10. dwight: Question: Does the time grow? Fact: No. The time remains constant regardless of whether you have ten items or ten million.
11. michael: Wait doesn't the hash guarantee every key has its own index?
12. dwight: False. Collisions are inevitable, not optional.
13. michael: I knew this all along, I was just too busy being the best boss!

## S06: How hash tables work (michael+dwight)

1. michael: I have so many files but finding anything takes forever.
2. dwight: A hash table acts like a digital dictionary with key-value pairs.
3. michael: Does it just guess or is there real math involved?
4. dwight: No guessing; a hash function uses a formula to find the index.
5. michael: Wait, wait! If I have the key, does my World's Best Boss mug finally get Toby to write it?
6. dwight: The hash calculates the exact spot to retrieve that stored value.
7. michael: Isn't searching through everything just fine why do we need this?
8. dwight: Linear search is slow but a hash makes finding data instant.
9. michael: What if two different keys accidentally point to the same spot?
10. dwight: Collisions happen sometimes but secondary strategies resolve the conflict.
11. michael: But what if my key is huge like a whole paragraph?
12. dwight: The input size varies but the resulting hash index is always small.
13. michael: Wait, wait! I knew that all along! My screenplay Threat Level Midnight always had the plot twist!
14. dwight: False. The hash value is fixed regardless of input length.

## S07: How hash tables work (michael+dwight)

1. michael: I have a million things to find really fast!
2. dwight: A hash table is just a giant organized array.
3. michael: But how does the map know where to put things?
4. dwight: We use a hash function to crunch it into a number.
5. michael: Wait, what if two things get that same number?
6. dwight: That creates a collision because the function isn't perfect.
7. michael: So if everyone fights for the chair, does it crash?
8. dwight: We use a strategy to handle the overlap and stay fast.
9. michael: I knew it all along, thanks for the clear explanation!
10. dwight: False.
11. michael: Because the primary goal is speed for everyone!
12. dwight: We can insert, look up, and remove in constant time.
13. michael: I just forward it along to ensure everyone gets their stuff fast.

## S08: How hash tables work (michael+dwight)

1. michael: Why can't I just search this massive list one by one?
2. dwight: False! You'd have to count every single beet manually before picking it up.
3. michael: So what is that special formula you mentioned for finding beets?
4. dwight: It's a hash function. It turns your key into a direct address.
5. michael: Okay, so that small number points directly to the value?
6. dwight: That index acts like a house number. You don't walk streets.
7. michael: But what if two keys end up at the same address? Collision!
8. dwight: They share the bucket. That's how we maintain constant time.
9. michael: So real-world tables aren't perfect because collisions happen?
10. dwight: Question: Collisions are an unavoidable part of how these tables work.
11. michael: I think my hash function can turn input into a unique number!
12. dwight: False. Collisions are guaranteed to happen eventually.
13. michael: Wait, I knew it all along!
14. dwight: I studied hash maps since Mose's age!

## S09: The TCP three-way handshake (dwight)

1. dwight: Can you really just shout your data across the internet?
2. dwight: False. Before any byte is exchanged, these two entities must prove they can send and receive.
3. dwight: Step one is the client sending a signal asking to connect.
4. dwight: Then the server replies confirming it hears you and wants to talk too.
5. dwight: But how does this fix machines that have never talked before?
6. dwight: The handshake solves the tricky problem of syncing across an unreliable network.
7. dwight: Imagine two farmers who have never met, separated by a stormy field.
8. dwight: They must first agree on soil conditions and timing before planting.
9. dwight: Even if packets drop or delay arrives, both parties stay locked in readiness.
10. dwight: That synchronized agreement ensures your information never gets lost or out of order.

## S10: The TCP three-way handshake (dwight)

1. dwight: Why does my computer do this weird dance first?
2. dwight: TCP needs a handshake to agree before sending data.
3. dwight: The client sends a SYN packet to request that link.
4. dwight: It's like asking for a deal, but we start right here at step one.
5. dwight: The server replies with a SYN-ACK containing both answers.
6. dwight: It confirms your request while proposing its own sequence number.
7. dwight: You must send the final ACK packet to confirm receipt fully.
8. dwight: Three packets exchanged and now both machines know exactly where they are.
9. dwight: Without this dance, a computer sends data immediately blindly.
10. dwight: False. If they don't dance, computers send data blind.
11. dwight: Now you know why the handshake exists for reliable talk.
12. dwight: This ensures data arrives intact. No errors. Just perfect order.

## S11: The TCP three-way handshake (dwight)

1. dwight: So you think one packet is enough to start a conversation?
2. dwight: False. That's like waving at a stranger and expecting a hug.
3. dwight: You want to send data? We need three steps, not two.
4. dwight: Without it, your phone crashes trying to talk to Google Maps.
5. dwight: First shout: Client screams SYN. Second shout: Server screams SYN-ACK back.
6. dwight: Wait, two shouts are agreement. The third is the silence after.
7. dwight: Without that final ACK, your screen goes black instantly.
8. dwight: It's not about talking. It's agreeing exactly where we are standing in the stream.
9. dwight: False. You need three voices to be sure the song plays right.

## S12: The TCP three-way handshake (dwight)

1. dwight: What exactly IS this TCP three-way handshake doing?
2. dwight: It is a mandatory setup before any data flies anywhere!
3. dwight: Wait why do we need to talk before sending bytes?
4. dwight: Because TCP demands a handshake or your packets fail!
5. dwight: Step one the sender blasts a SYN segment out.
6. dwight: Step two receiver replies SYN-ACK to say yes fast!
7. dwight: And step three sender sends ACK to seal the deal!
8. dwight: Does this only happen once per entire long session?
9. dwight: No! You must restart handshake when you close connection!
10. dwight: Every time you open a new tab it repeats again.
11. dwight: False. Bears. Beets. Battlestar Galactica.

## S13: How HTTPS encryption works (michael+dwight)

1. michael: Why does that little lock mean safety?
2. dwight: That lock means you're using HTTPS, which scrambles data.
3. michael: I just had the best idea in Scranton history!
4. dwight: The certificate proves your identity to the browser.
5. michael: Wait, I didn't realize I needed a badge!
6. dwight: Once verified, both create a session key to lock chat.
7. michael: So I'm basically the world's greatest cryptographer!
8. dwight: False. We both generate a unique password for us.
9. michael: Wait, so without the lock I'm not safe?
10. dwight: Without HTTPS, data is intercepted by anyone on the network.
11. michael: Unbelievable, I do the nicest thing by keeping you safe!
12. dwight: Without a lock, anyone on the network can read your packets.

## S14: How HTTPS encryption works (michael+dwight)

1. michael: So if I type my URL, how does it turn into a secret code before my boss sees it?
2. dwight: False. HTTPS scrambles your data with a secret key only the recipient can unscramble.
3. michael: Wait, does my browser get a gold-standard ID card from the World's Best Boss to check if the server's tower of power is real?
4. dwight: Yes. It verifies the entity responding is exactly who it claims to be via the certificate.
5. michael: Once I know it's real, what happens before I send my password or credit card number?
6. dwight: A handshake protocol negotiates unique keys so only we can talk, no one else listening in.
7. michael: So if Toby tries to read my secrets while we talk behind closed doors, does that padlock stop him?
8. dwight: The icon protects the connection to that specific site, not your entire online life.
9. michael: Then what have I been LEARNING all this time?! Just clicking links in plain sight?

## S15: How HTTPS encryption works (michael+dwight)

1. michael: So does HTTPS mean the site is actually owned by me?
2. dwight: False. It's just HTTP wrapped in a secret tunnel.
3. michael: Okay so how does that locked box actually start?
4. dwight: The server shouts its public key at you to begin.
5. dwight: Yes. You verify the signature before trusting the host.
6. michael: You check a list? Like a giant digital ledger?
7. dwight: We verify the signature against a trusted list.
8. michael: So once we match, what makes sure no prying eyes read us?
9. dwight: We swap a secret password so only the two of us speak.
10. michael: Wait so the padlock proves I own it and not someone else?
11. dwight: No. It proves the pipe is sealed, not who sits in it.
12. michael: Oh my god so I am Beyoncé always!
13. dwight: False. You are just Michael Scott with a fear of hackers.

## S16: How HTTPS encryption works (michael+dwight)

1. dwight: That padlock proves your talk goes through a secure line.
2. michael: Why does that tiny lock mean my secrets are actually safe?
3. dwight: The scramble makes everything unreadable until Michael has the key.
4. michael: Wait, does that mean I have to give my password away?
5. dwight: False. That badge is just ID; it isn't a password you type.
6. michael: So the website already knows I am me before I say anything?
7. dwight: HTTPS uses a digital handshake to prove identity instantly.
8. dwight: Even if packets are stolen, the rest looks like random nonsense.
9. michael: I know this all along; I'm just saving the world today.

## S17: What is a deadlock (michael+dwight)

1. michael: What exactly is a deadlock?
2. dwight: It's when two processes wait forever for resources.
3. michael: So just holding a coffee cup?
4. dwight: False. Each must hold something while waiting.
5. michael: Wait, I need Toby to let me out!
6. dwight: And he needs you to give him the key.
7. michael: So we can't just take the resource back?
8. dwight: The system will freeze until one gives up.
9. michael: Like cars stuck in beets on the farm!
10. dwight: No. A light that never turns green.
11. michael: I knew all along! Just needed to stop!
12. dwight: False. Your code will hang until you fix it.

## S18: What is a deadlock (michael+dwight)

1. michael: Why aren't my two computers working at all?
2. dwight: They are waiting for each other, not running out of paper.
3. dwight: Mutual exclusion, hold and wait, no preemption, circular wait.
4. michael: It's like holding my briefcase while begging for cash!
5. dwight: Exactly, keeping resources while requesting new ones.
6. dwight: A keeps box one while waiting for box two to unlock it.
7. michael: That's the exact struggle I faced in my first deal!
8. dwight: A freezes waiting for B, and B freezes waiting for A forever.
9. michael: The entire network stops moving because no one has the key!
10. dwight: One process must terminate to free the locked boxes for use.
11. michael: Sometimes killing the offender is the only way to save us!

## S19: What is a deadlock (michael+dwight)

1. michael: Wait, what exactly is a 'deadlock'?
2. dwight: A deadlock occurs when processes wait for each other's resources.
3. michael: So like a traffic jam where nobody's moving but everyone keeps getting stuck?
4. michael: But computers don't have cars, so how does it happen?
5. dwight: It happens when tasks fight over CPU time or memory.
6. michael: So if two people need the same file?
7. dwight: That is accurate. If both need shared resources, you deadlock.
8. michael: Wait, so it needs four specific things to happen?
9. dwight: Yes. If even one condition isn't met, you won't get stuck.
10. michael: So it needs four things? Like mutual exclusion and hold and wait?
11. dwight: Correct. Process A waits while holding Resource 1.
12. michael: Wait, does that mean my entire workflow is permanently halted?
13. dwight: Yes. Unlike traffic, time does not resolve a deadlock.
14. michael: So the only way to win is to kill one process?
15. dwight: False. You have to kill and restart one process.
16. michael: Wait, so if I restart my process, everything moves?

## S20: What is a deadlock (michael+dwight)

1. michael: What exactly is this thing called a deadlock?
2. dwight: Question: Does Process A wait for B while holding X? Fact: Yes.
3. michael: So mutual exclusion means only one process can use a printer?
4. dwight: Question: Only one process can hold that printer handle at once.
5. michael: And hold and wait? That sounds like me needing coffee AND keys.
6. dwight: You use one thing while waiting for another resource too.
7. michael: So we just kill a process to fix it? Like firing Toby?
8. dwight: Yes. The OS must terminate one process to break the cycle.
9. michael: No, God, no, God please no!
10. dwight: Question: Why do some processes never finish if they just wait for each other?
11. michael: I knew it all along, I always knew this!

## S21: How garbage collection works (dwight)

1. dwight: My computer slows down with no heavy task. Why?
2. dwight: Garbage Collection cleans unused objects automatically.
3. dwight: It works hard to make room for new stuff.
4. dwight: If nothing points to it, the GC assumes it's trash.
5. dwight: You do not need special code to tell the computer.
6. dwight: The runtime environment handles allocation and deallocation fully.
7. dwight: No, it runs continuously without you pressing any button.
8. dwight: It is always watching, ready to act the instant possible.
9. dwight: I am clearing the trash to make room for new inventory.
10. dwight: The system acts when heap usage hits that internal adjusted limit.
11. dwight: People say they must manually delete things to stop leaks.
12. dwight: False. The system handles it automatically if you forget.
13. dwight: The GC cleans up your mess while you are ignoring it.

## S22: How garbage collection works (dwight)

1. dwight: Why does my computer slow down suddenly?
2. dwight: Hoarding unused data causes that specific slowdown you see.
3. dwight: Garbage Collection reclaims space automatically so it helps you.
4. dwight: Without it, you'd have to manually delete everything yourself.
5. dwight: He traces connections from those active roots very carefully.
6. dwight: Any unmarked item is considered abandoned and gone forever.
7. dwight: It clears the land so new data can plant efficiently.
8. dwight: No buttons to press for this automatic cleanup ever.
9. dwight: People make this mistake constantly. They think objects stay forever, and they are wrong.
10. dwight: A memory leak stops your program from working entirely eventually.
11. dwight: The system handles it all on its own without you.

## S23: How garbage collection works (dwight)

1. dwight: So why doesn't my program crash if I just fill up the house forever?
2. dwight: False. It hunts things nobody can reach, not stuff you simply forgot about.
3. dwight: It only touches memory that is truly abandoned, like a car parked in the ditch forever.
4. dwight: In Java or dot net you just write your logic, no fancy delete commands needed at all.
5. dwight: It starts when the house gets too crowded or memory crosses that dangerous red line.
6. dwight: Once it sweeps, that space snaps back instantly for your next big project immediately.
7. dwight: So unlike C where forgetting free is a suicide note, here nothing ever stops you from living.

## S24: How garbage collection works (dwight)

1. dwight: How does garbage collection actually work without me doing anything?
2. dwight: Garbage is just memory with nothing pointing to it anymore.
3. dwight: Wait, so if I forget something, does the system know?
4. dwight: False. The system scans every object, checks its links, and discards the dead ones.
5. dwight: It watches the heap, finds the trash, and throws it out automatically.
6. dwight: So instead of manually deleting objects, I just stop creating them.
7. dwight: What if a beginner tries to delete too much by hand?
8. dwight: Imagine typing 'delete this' on every variable in C plus plus.
9. dwight: You might break the program, but my garbage collector never forgets.
10. dwight: I could accidentally use deleted space and cause a memory leak crash.
