# Blind rating sheet: a3_writer_temperature (local)

Rate each script 1-5 in ratings.csv: **makes_sense** (simple, and does each line follow?) and **in_character** (does each line sound like the one saying it?). Do not open blind_key.json first.

## S01: Binary search (michael+dwight)

1. michael: Why does everyone say Binary Search is the fastest way?
2. dwight: False. You cannot search an unsorted list and expect results.
3. michael: So I need to organize my desk before looking for anything?
4. dwight: Only then does the algorithm have any chance of working.
5. michael: Okay so what is this magic trick actually called?
6. dwight: You check the center item and immediately throw away fifty percent.
7. michael: Wait so I cut the pile in half every single time?
8. dwight: Yes. You narrow the range until only one possible location exists.
9. michael: For a billion items I find it in only thirty steps?
10. dwight: One billion items requires no more than thirty comparisons total.
11. michael: I always knew this shortcut was the key to true efficiency!

## S02: Binary search (michael+dwight)

1. michael: Wait, why does binary search fail on my unsorted contacts?
2. dwight: False. It fails because you cannot eliminate halves without a sorted order.
3. michael: Then you repeat the process on the remaining half until found!
4. dwight: You eliminate chunks instead of checking one item by one.
5. michael: It's exponentially faster than checking items one by one!
6. dwight: Each step eliminates roughly half the remaining possible indices.
7. michael: One billion numbers? I just find it in thirty steps!
8. dwight: Even with a billion numbers, the algorithm finds the item in thirty steps.
9. michael: I knew this all along! I've been writing about it in my screenplay!
10. dwight: The time complexity is O of log n. The growth is logarithmic.

## S03: Binary search (michael+dwight)

1. michael: Why can't I just guess the middle name?
2. dwight: False. Binary search fails on unsorted lists.
3. michael: So I sort everyone by how much they love me?
4. dwight: You must arrange names alphabetically first.
5. michael: Oh no, do I have to check every office?
6. dwight: No. If the middle name is wrong, it skips half instantly.
7. michael: Like a magic eraser that deletes rooms?
8. dwight: Exactly. You throw away fifty percent of the list.
9. michael: Cutting it exactly in half like a perfect sandwich?
10. dwight: Mathematically precise. No guessing, just division.
11. michael: Is this faster than walking to Scranton?
12. dwight: Yes. It scales logarithmically, while linear search grows slowly.
13. michael: For a million people, it takes fewer than twenty steps?
14. dwight: Correct. One million items needs fewer than twenty checks.
15. michael: I just forward it along to my World's Best Boss mug!

## S04: Binary search (michael+dwight)

1. michael: Why can't I just use binary search on my messy contact list?
2. dwight: False. It fails if data is not sorted in order.
3. michael: So how does it actually find the number so fast?
4. dwight: It cuts the list in half with every single guess.
5. michael: What happens if the middle number isn't the one I'm looking for?
6. dwight: You discard the wrong half and compare to the new middle.
7. michael: Does this keep going until I finally find it?
8. dwight: Repeat until found or list empty, discarding half each time.
9. michael: Why is this method so much better than just guessing?
10. dwight: Logarithmic time means twenty steps for a million items.
11. michael: Sorting is key, and I knew all along that math was genius!

## S05: How hash tables work (michael+dwight)

1. michael: I have millions of items but searching takes forever!
2. dwight: Think like a digital dictionary instead of a phone book.
3. michael: But what if two different keys land in the same exact spot?
4. dwight: They don't stop us! That's why we use separate chaining!
5. michael: I knew that would happen! I saw that in my screenplay!
6. dwight: They use separate chaining, attaching lists to the spot.
7. michael: So whether I have ten or a billion, it's nearly instant?
8. dwight: Yes, average-case constant time works regardless of size.
9. michael: Wait, I heard simple counting letters works fine too!
10. dwight: False! Counting letters doesn't distribute data evenly, creating massive collisions.
11. michael: Unbelievable, I knew that all along!

## S06: How hash tables work (michael+dwight)

1. michael: You know, I've always believed that speed is just a matter of perspective!
2. dwight: False. A linear search checks every item one by one and takes forever.
3. michael: So maybe I need a special spell like in my screenplay?
4. dwight: Correct. A hash function takes a key and calculates an exact index instantly.
5. michael: So maybe I need a special spell like in my screenplay Threat Level Midnight?
6. dwight: False. We use complex formulas, not just counting characters in strings.
7. michael: What if two different keys hit the exact same spot? That would be terrible!
8. dwight: That is a collision, but our imperfect functions handle them efficiently every time.
9. michael: So maybe I need a special spell like in my screenplay, Threat Level Midnight?
10. dwight: False. Hash tables avoid slow linear searches so your data retrieval is instantaneous.

## S07: How hash tables work (michael+dwight)

1. michael: Why do we need special lists when regular ones exist?
2. dwight: False. Walking down a long line takes forever.
3. michael: Exactly! I knew it all along! Look at my mug!
4. dwight: A hash table stores pairs in an array via hashing.
5. michael: But how does the computer know which drawer to open?
6. dwight: It uses a hash function to turn keys into indices.
7. michael: Collisions? Oh, that's like when Toby steals my mug!
8. dwight: False. Collisions happen when multiple keys map to one index.
9. michael: So if I put something in, can I take it out fast?
10. dwight: Yes. You just go straight to the index and grab it.
11. michael: See? I told you! Everything is organized perfectly!
12. dwight: The goal is fast insertion, lookup, and removal operations.

## S08: How hash tables work (michael+dwight)

1. michael: It's inefficient! We scan the whole roster every time!
2. dwight: False. A hash table is a dictionary; you look up by key.
3. michael: O-what? Like my screenplay where I find the villain instantly!
4. michael: It's magic! A hash function turns the subject into comedy gold!
5. dwight: There is no magic. It is a deterministic algorithm mapping keys to indices.
6. michael: Oh, a collision! When two keys result in the same index!
7. dwight: When collisions occur, we use chaining to store multiple items at that spot.
8. michael: Wait... I see it now! The constant time O of 1 efficiency!
9. dwight: Yes, on average operations are O of 1. It is vastly faster than linear search.

## S09: The TCP three-way handshake (dwight)

1. dwight: Why does my phone wait so long for a site?
2. dwight: It isn't waiting; it is establishing a TCP three-way handshake.
3. dwight: Because TCP requires both sides to agree on initial sequence numbers.
4. dwight: A single packet exchange cannot guarantee both parties have successfully received each other's messages.
5. dwight: This specific process establishes a reliable path before any data transmits.
6. dwight: This ensures no data gets lost or left hanging.
7. dwight: Wait, isn't that just for starting connections?
8. dwight: That is a common mistake; the handshake also occurs during termination using FIN packets.
9. dwight: What about when I close an app?
10. dwight: Just as you introduce yourself before talking, you must formally say goodbye.
11. dwight: Otherwise no data is lost or left hanging in the digital ether.

## S10: The TCP three-way handshake (dwight)

1. dwight: Why do computers need to shake hands before talking?
2. dwight: Because TCP needs a reliable connection before any data.
3. dwight: Without this handshake, who knows if the other is listening?
4. dwight: Exactly three messages exchange the sequence numbers right now.
5. dwight: Host A starts by sending that red packet out first.
6. dwight: How do we know they can actually talk back properly?
7. dwight: Three short messages prove both sides are capable of sending.
8. dwight: Why does matching those numbers matter so much for us?
9. dwight: They agree on the start so nothing gets lost in translation.
10. dwight: The handshake builds the solid foundation before any brick.
11. dwight: False. You cannot build a house without a strong basement.

## S11: The TCP three-way handshake (dwight)

1. dwight: Why does my internet feel like it's taking forever?
2. dwight: That delay is the TCP three-way handshake setup.
3. dwight: The first step involves the client sending a SYN request.
4. dwight: The second step is the server responding with a SYN-ACK.
5. dwight: So that's it? The server just said yes?
6. dwight: No, not quite. The final step requires an ACK segment.
7. dwight: It is like the receiver saying they understand the rules.
8. dwight: Why go through all that trouble? Can't we just skip?
9. dwight: This ensures both parties are ready to exchange data.
10. dwight: Wait, so the connection fails if we skip?
11. dwight: False. Without all three steps, data cannot be transmitted.
12. dwight: That is why your internet feels like it's taking forever.

## S12: The TCP three-way handshake (dwight)

1. dwight: Why does my phone take three seconds to load a webpage?
2. dwight: That's the TCP handshake, setting up a reliable line before sending any data.
3. dwight: It takes exactly three steps: you ask, they agree, and you confirm everything.
4. dwight: This ensures both parties agree on sequence numbers to synchronize their data streams perfectly.
5. dwight: If you forget that final hello, the server assumes you quit mid-move entirely.
6. dwight: Without that last confirmation, the connection dies and they walk away completely forever.
7. dwight: False. Skip the last step and the line goes dead instantly right now.
8. dwight: I don't care about your guesses when I know exactly how it works today.

## S13: How HTTPS encryption works (michael+dwight)

1. michael: Wait, isn't HTTPS totally different from HTTP?
2. dwight: False! It's just HTTP wrapped inside a locked TLS tunnel.
3. michael: Formerly known sounds so weird and fancy!
4. dwight: Think of it like swapping a sticky note for a sealed envelope.
5. michael: I knew certificates were key before I started!
6. dwight: A certificate acts like a driver's license proving who the server is.
7. michael: Handshake? That's such a poetic way to connect!
8. dwight: The handshake agrees on a code before whispering secrets.
9. michael: Without encryption anyone could steal my data like keys!
10. dwight: HTTPS scrambles packets so strangers cannot read your messages.
11. michael: So I'm always the security expert everyone trusts!
12. dwight: Port 443 keeps your private stuff safe from prying eyes.

## S14: How HTTPS encryption works (michael+dwight)

1. michael: Why does my site have a lock?
2. dwight: The lock means you are using HTTPS.
3. michael: It's the most advanced security ever!
4. dwight: False. It uses a session key.
5. michael: How does it know I'm safe?
6. dwight: The browser checks the digital certificate.
7. michael: How do we keep our chat secret?
8. dwight: They share a key no one else knows.
9. michael: Can hackers steal our messages?
10. dwight: No. The packet is useless without the key.
11. michael: Does it work on all traffic?
12. dwight: Yes. Port 443 means secure connection.
13. michael: Is it only when I log in?
14. dwight: No. It protects every single data packet.
15. michael: Wait, what? I thought it was fake!
16. dwight: The lock is real. Your data is safe.

## S15: How HTTPS encryption works (michael+dwight)

1. michael: So does HTTPS mean my data is secret?
2. dwight: False. The browser checks your ID before you even speak.
3. michael: How does the site know I am actually me?
4. dwight: Server sends digital certificate to prove identity.
5. michael: My browser checks it against a trusted authority list!
6. dwight: Your browser verifies the certificate against that list.
7. michael: We make a unique combination lock for this visit!
8. dwight: Both sides generate a session key to encrypt data.
9. michael: Without it, anyone can sniff those open packets!
10. dwight: False! That data is sitting there in plain sight for anyone to read!
11. michael: It protects my bank login so no one reads it!

## S16: How HTTPS encryption works (michael+dwight)

1. michael: Why does my browser show a padlock icon?
2. dwight: That lock means HTTPS encrypts your traffic safely.
3. michael: It's because I'm here! The world's best boss!
4. dwight: Transport Layer Security TLS encrypts the data stream.
5. michael: Like my screenplay! You give me the script NOW!
6. dwight: Public key locks, private key unlocks remotely.
7. michael: Before we send anything, we do a handshake!
8. dwight: False. They verify the server's digital certificate first.
9. michael: Oh no! Then it's like sending letters in plain text!
10. dwight: Without HTTPS, attackers can read your passwords easily.
11. michael: That's where my karate skills come in! I punch them!
12. dwight: False. HTTPS stops attackers from changing your data.
13. michael: Well, usually we use port eighty, but my company mandates four-four-three!
14. dwight: HTTP uses port 80, HTTPS uses port 443.
15. michael: No no no! It happens super fast! Like when I call my boss for a quick chat!
16. dwight: False. The handshake takes just a few milliseconds.
17. michael: Wait, I thought the padlock meant the site is free?
18. dwight: False. It means a verified encrypted connection.

## S17: What is a deadlock (michael+dwight)

1. michael: What does a deadlock mean for my code?
2. dwight: It is when two processes wait forever for each other.
3. michael: It's like being trapped in a locked room!
4. michael: So I need four specific things to happen?
5. dwight: You must break at least one rule to avoid the trap.
6. michael: Both are holding something and waiting forever!
7. dwight: Exactly. Neither can proceed without the other.
8. michael: Nobody can eat because they all grab their left fork!
9. dwight: That is exactly how a deadlock works!
10. michael: I just need to fire one process!
11. dwight: You must break the cycle by releasing a lock.
12. michael: So I just need to make sure everyone's locks follow my personal order?
13. dwight: False. You must acquire all locks in a consistent sequence.

## S18: What is a deadlock (michael+dwight)

1. michael: Why does my computer freeze when I open two files?
2. dwight: That is a deadlock where neither party can move forward.
3. michael: So how do we know for sure it is actually happening?
4. dwight: We check if all four specific conditions exist together.
5. michael: Can you show me a picture of what that circular waiting looks like?
6. dwight: Yes visualize it as a graph where threads wait in a circle.
7. michael: Is this just a theory that only happens on super complex servers?
8. dwight: Absolutely not they happen when processes lock resources simultaneously.
9. michael: Wait so if I am a beginner why am I getting stuck on this?
10. dwight: Because you overthink complexity before understanding the basic loop.
11. michael: I knew that moment was coming all along.
12. dwight: False.

## S19: What is a deadlock (michael+dwight)

1. michael: I heard computers get stuck forever, but I don't get it.
2. dwight: A deadlock is when two processes wait for each other's resources!
3. michael: That sounds like being in a room with someone holding the door.
4. dwight: False. Unlike traffic jams, deadlocks never resolve themselves naturally.
5. michael: So if I break one rule, like letting go of the hammer, it works?
6. dwight: Yes. If you release your resource or stop waiting, the loop breaks.
7. michael: Wait, so I hold a hammer but need a screwdriver? That's crazy!
8. dwight: Exactly. You keep one tool while desperately asking for another you don't have.
9. michael: Oh, I see! It's like a cycle where everyone waits for the other to start!
10. dwight: No. It is a circular chain where both processes wait for the other forever.
11. michael: So we just have to manually kill and restart them? Seems harsh!
12. dwight: Yes. Manual intervention is often the only guaranteed way to break it.
13. michael: No! I don't want to lose all my progress!

## S20: What is a deadlock (michael+dwight)

1. michael: My computer froze! What exactly is a deadlock?
2. dwight: It happens when two threads hold resources each needs.
3. michael: So they're all waiting on each other? What rules?
4. dwight: False. It's also no preemption and circular wait, like a chain of guards.
5. michael: So imagine two people trying to open each other's doors?
6. dwight: Person A holds a key but waits for Person B.
7. michael: If they both wait, neither can move forward at all!
8. dwight: Process A waits for Process B's resource, but it holds its own!
9. michael: So if this happens, the whole server stops moving!
10. dwight: It freezes servers or databases until someone acts.
11. michael: That means we need a plan to break the circle!

## S21: How garbage collection works (dwight)

1. dwight: Wait, why does my computer slow down? I do nothing but it's lagging.
2. dwight: It is garbage collection finding unused memory. That pile of old beet leaves takes space until GC cleans it.
3. dwight: So how does it know what to throw away? It marks roots like your login, then sweeps connected things.
4. dwight: What happens to unmarked junk? They are deleted because the tri-color marking overhead counts pointers.
5. dwight: Wait, so GC is hard to optimize? Yes, because overhead scales with pointer count, not raw buffer size.
6. dwight: Does GC mean I never worry? False. You still need clean code or the GC gets confused.
7. dwight: I don't care if you write bad stuff. Just write clean code so the machine knows exactly what to keep.

## S22: How garbage collection works (dwight)

1. dwight: So if I make a million objects, will my computer crash?
2. dwight: False! Garbage collection reclaims space for unreachable objects.
3. dwight: Okay so it cleans up automatically but how does it know?
4. dwight: He starts from active data points in your code and follows every connection outward.
5. dwight: So if that object isn't tied to active points?
6. dwight: It becomes garbage because it is no longer referenced.
7. dwight: Does that mean I have to press a button to make it clean?
8. dwight: False! The collector runs in the background always while you type.
9. dwight: Why go through all this trouble why not just delete manually?
10. dwight: It stops you from messing up by touching freed memory, which causes crashes.
11. dwight: I'm not here to fix your memory leaks, but the system will.

## S23: How garbage collection works (dwight)

1. dwight: So, if I write code and forget to delete a variable, does my computer just crash because there's too much memory?
2. dwight: False! Garbage collection is an automatic system that reclaims space occupied by objects no longer referenced.
3. dwight: But how does the computer know which variables are useless and which ones I actually need?
4. dwight: Does the garbage collector run every time I press Enter or hit Save?
5. dwight: It runs automatically in the background without requiring a developer to call a specific command.
6. dwight: Okay, so it runs itself... but does that mean the old data is still sitting around somewhere waiting to be found?
7. dwight: No! The space is completely reclaimed and available for reuse immediately after the cleanup finishes.
8. dwight: So basically, it's like a janitor who never sleeps and keeps the office clean so I can keep working?
9. dwight: Correct! It automatically frees memory so developers do not have to manually delete objects.

## S24: How garbage collection works (dwight)

1. dwight: Why does my computer suddenly slow down?
2. dwight: It's not the program slowing down; it's memory management cleaning up old data.
3. dwight: Garbage collection reclaims that space immediately for new objects.
4. dwight: But does it really do that all by itself without me telling it?
5. dwight: Exactly, developers don't need to write any delete code at all.
6. dwight: If I create a new object, does it start empty or do I fill it first?
7. dwight: No, managed objects start clean and ready to use immediately.
8. dwight: Okay, when does it actually decide to stop and clean up everything?
9. dwight: It decides based on a specific threshold when the heap gets too full.
10. dwight: Wait, if I forget to delete something, won't my program crash from running out of space?
11. dwight: Not necessarily, the system finds them and frees them up eventually.
