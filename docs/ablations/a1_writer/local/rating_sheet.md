# Blind rating sheet: a1_writer (local)

Rate each script 1-5 in ratings.csv: **funny** (would you keep watching?) and **makes_sense** (does each line follow, and is it clear?). Do not open blind_key.json first.

## S01: Binary search (michael+dwight)

1. michael: Binary search is when two people search for something together, like me and Jan.
2. dwight: False. It's like finding a word in a dictionary by splitting the pages in half each time.
3. michael: So if I'm looking for 'Dwight' in a list of 100 names, I check the 50th name first? That's where Jan would be!
4. dwight: Exactly. If it's not there, you discard half the list and repeat - because the list is sorted, you always know which half to keep.
5. michael: Wait, so it can find an item in 20 steps even if there are a million items?
6. dwight: Yes. A common mistake is using it on unsorted data - always sort first!
7. michael: So binary search is when two people search... like me and Jan?
8. dwight: That's a misunderstanding. It's not about two people - it's about dividing the problem in half each time.

## S02: Binary search (michael+dwight)

1. michael: I use a parrot and a magnifying glass to find a binary hidden in a room. That's binary search!
2. dwight: Binary search is a method to find a specific item in a sorted list by repeatedly dividing the search interval in half.
3. michael: So I pick the middle page, like if I'm looking for Smith and it's Jones, I throw out the second half?
4. dwight: Exactly. Each guess halves the remaining options. Even a million items take only 20 guesses.
5. michael: Wait, so it's way faster than looking one by one? Like finding a song in a library?
6. dwight: Yes, but only if the data is sorted. Otherwise, it's like searching a shuffled deck of cards.
7. michael: Ah! So binary search is just me and my parrot, magnifying glass in hand, hunting for the World's Best Boss mug! That's what she said!

## S03: Binary search (michael+dwight)

1. michael: What is binary search?
2. dwight: Binary search is a method to find a target in a sorted array. It only works if the array is sorted first. If you try it on unsorted data, it won't work.
3. michael: How does it find the target?
4. dwight: It compares the target to the middle element of the array. If the target is smaller, it searches the left half; if larger, the right half.
5. michael: Why is this efficient?
6. dwight: Each step cuts the search area in half, so it only takes log₂n steps. For big arrays, this is much faster than checking every element.
7. michael: What if the array isn't sorted?
8. dwight: Binary search won't work. It's a common mistake to use it on unsorted data. Always sort first.
9. michael: Why does this matter for big datasets?
10. dwight: For 1,000,000 elements, binary search takes about 20 steps. Linear search would take 1,000,000 steps.
11. michael: I knew it all along. I once sorted a spreadsheet with 500 rows in my head.
12. dwight: That's not sorting. That's a spreadsheet. And it's still not binary search.

## S04: Binary search (michael+dwight)

1. michael: What even is binary search?
2. dwight: Binary search is a method to find a target in a sorted list by repeatedly splitting the list in half. It only works if the data is sorted first.
3. michael: How does it actually find the target?
4. dwight: It compares the target to the middle element each time. If the target is smaller, it searches the left half; if larger, the right half.
5. michael: What happens after each comparison?
6. dwight: Each step cuts the number of elements to search in half. So after one step, you're left with half the original data.
7. michael: Why is this faster than other methods?
8. dwight: Because it runs in O of log n time. This means it scales efficiently even for huge datasets, like searching through millions of items quickly.
9. michael: How many steps would it take for 1,000 items?
10. dwight: At most 10 steps. Since each step halves the data, two to the power of ten equals 1,024, so 10 steps cover up to 1,000 elements.
11. michael: So binary search is just... splitting the problem in half every time?
12. dwight: That's an efficient way to find things.

## S05: How hash tables work (dwight+michael)

1. dwight: What is a hash table?
2. michael: It's like a dictionary where you store data as key-value pairs. Like using a person's name to find their phone number.
3. dwight: How does it find where to store a key?
4. michael: It uses a hash function to turn the key into a specific index. That tells it exactly where to put the value.
5. dwight: What if two keys go to the same spot?
6. michael: That's a collision. It happens when different keys hash to the same index. It's like two people trying to sit in the same chair.
7. dwight: How do you fix that problem?
8. michael: You use methods like separate chaining, where you add a list, or open addressing, where you find the next open spot.
9. dwight: Why are they so fast?
10. michael: Because they have average O of 1 time for inserts and lookups. Even with a million entries, it's like magic.
11. michael: That's what she said.

## S06: How hash tables work (dwight+michael)

1. dwight: I'm gonna hash these beets into a table for storage. That's how it works, right?
2. michael: It's like my phone book, but faster. I could look up Jan's number in seconds!
3. michael: A hash function turns the key into an array index, like "apple" becomes 42.
4. dwight: So if two beets hash to the same spot, we just stack them? Like a beet tower?
5. michael: Exactly! Like my linked list of Jan's phone numbers. Even if there's a collision, I manage it with style!
6. michael: The average time to find data is O of 1, like looking up "Michael Scott's favorite coffee" in one page.
7. dwight: So if my hash function is bad, I get too many beet towers? That's not efficient.
8. michael: Right! Like when I tried to hash my screenplay and it collapsed. Resize the table or use a better hash - like my karate moves!
9. michael: That's why I'm efficient. With the right setup, like my World's Best Boss mug, everything works!
10. dwight: False. Hash tables are for beet storage, not data. My cousin Mose invented them. He also knows karate.

## S07: How hash tables work (dwight+michael)

1. dwight: How do I arrange beets in a table to survive bear attacks?
2. michael: A hash table is like a kitchen cabinet with labeled drawers. Each item gets a specific drawer based on its name.
3. dwight: So I hash a beet to a number and put it in that drawer?
4. michael: Exactly. When you add "apple," the hash function converts it to 3, and stores it in drawer 3.
5. dwight: If two beets hash to the same drawer, do I just stack them?
6. michael: We use a linked list in drawer 3 to store both. This is called chaining. No data is lost.
7. dwight: So I can find any beet in 1.2 steps? That's faster than my cousin Mose's beet truck!
8. michael: Yes, but never use a mutable beet as a key. Its hash might change, and it becomes impossible to find.
9. dwight: So if a beet changes its name, it can't be found?
10. michael: False. Hash tables are just a way to organize beets in a table, like my beet farm's inventory system. That's what I said.

## S08: How hash tables work (dwight+michael)

1. dwight: What if I think a hash table is just a list where data is stored in order?
2. michael: A hash table is like a dictionary. It stores data as key-value pairs. For example, 'Dwight' maps to 'Schrute Farms'.
3. dwight: How does the hash table know where to put each key?
4. michael: It uses a hash function. A rule that turns any key into a number. Which becomes an index in an array. Like 'Dwight' might hash to index 5.
5. dwight: What happens if two different keys hash to the same index?
6. michael: That's a collision. Both 'Dwight' and 'Donna' might hash to index 5. The table needs a way to handle this so both values can coexist.
7. dwight: How does the hash table handle collisions?
8. michael: It uses methods like chaining. Adding a linked list to the slot. Or open addressing. Probing nearby slots.
9. dwight: Why does the hash function matter for performance?
10. michael: A strong hash function spreads keys evenly, reducing collisions. But even with a perfect hash function, collisions are inevitable. If there are more keys than slots - this is the pigeonhole principle.
11. michael: That's what she said.

## S09: The TCP three-way handshake (dwight)

1. dwight: You think TCP just says "hello" once and connects?
2. dwight: False. It needs three steps to make sure both sides are ready.
3. dwight: Imagine you're at a party. You wave, they wave back, then you both shake hands.
4. dwight: If only one side waves, the other might wait forever or send data to no one.
5. dwight: You're thinking, "What if the server sends data before the handshake?
6. dwight: That would be like trying to talk before the other person even waves. It's chaos.
7. dwight: It's like agreeing on a secret handshake with a code - both sides need to know it.
8. dwight: You're thinking, "Why not just one wave?" But then you'd be the one waiting for a reply that never comes.
9. dwight: You're thinking, "What if the first message gets lost?
10. dwight: Then the client tries again - and the server knows to send the SYN-ACK again.
11. dwight: You're thinking, "This is overkill." But without it, you'd be the one waiting for a reply that never comes.

## S10: The TCP three-way handshake (dwight)

1. dwight: You think TCP just sends data and hopes for the best?
2. dwight: False. It does a three-way handshake first. Question: Why?
3. dwight: You're thinking... wrong. Let me show you.
4. dwight: Imagine you're trying to talk to a friend on the phone. You say, "Hey, can we chat?" They say, "Sure, I'm ready." You say, "Great, I'm ready too.
5. dwight: It ensures both sides are ready to talk, like agreeing on a language before a conversation.
6. dwight: You're thinking, "Why not just send data?" But without this, packets could get lost or duplicated.
7. dwight: A common mistake is thinking the handshake is optional. It's not. Without it, your connection could be unreliable or broken.
8. dwight: Now you know why your browser doesn't just throw data at the internet like a confused bear.

## S11: The TCP three-way handshake (dwight)

1. dwight: What is the TCP three-way handshake?
2. dwight: It's a process to establish a reliable connection between a client and server before sending data.
3. dwight: It uses three steps: SYN, SYN-ACK, and ACK. This ensures both sides agree on sequence numbers.
4. dwight: How does the handshake work step by step?
5. dwight: First, the client sends a SYN packet to the server.
6. dwight: The server replies with a SYN-ACK packet, confirming it's ready.
7. dwight: Finally, the client sends an ACK packet to confirm the connection.
8. dwight: Why is synchronizing sequence numbers important?
9. dwight: Sequence numbers help track data packets so neither side loses or duplicates them.
10. dwight: Without synchronization, packets might arrive out of order or be lost on an unreliable network.
11. dwight: Does the handshake add extra network traffic?
12. dwight: Yes, it adds about 3-4 percent overhead because three packets are exchanged.
13. dwight: This is why accessing a new website feels slightly slower.
14. dwight: What happens if the connection fails or times out?
15. dwight: The handshake re-establishes the connection automatically.
16. dwight: It prevents one side from assuming a connection exists while the other doesn't.
17. dwight: So the handshake is just... a polite way to say, "Hey, I'm ready. You ready? Yep, I'm ready too.

## S12: The TCP three-way handshake (dwight)

1. dwight: Why is it called a three-way handshake if it only needs two steps?
2. dwight: It takes three steps: SYN, SYN-ACK, and ACK. Both sides confirm the connection and agree on parameters. Fact 2 and 6.
3. dwight: The first step starts the connection. The server replies with SYN-ACK to confirm it's ready. The client finishes with ACK to confirm the connection.
4. dwight: Why do they need to agree on sequence numbers?
5. dwight: To make sure data arrives in order. If they don't agree, the receiver might get a jumble of packets. Fact 3 and 8.
6. dwight: How does this prevent data loss?
7. dwight: By syncing both sides before sending data. Otherwise, you'd send packets to a device that isn't ready. Fact 4 and 5.
8. dwight: How many packets are actually exchanged?
9. dwight: Exactly three: one from the client, two from the server. That's why it's called a three-way handshake. Fact 7.
10. dwight: It's a three-step process, not a two-step dance. The terminology is precise.

## S13: How HTTPS encryption works (michael+dwight)

1. michael: What is HTTPS encryption? Is it like a secret code only the website can read?
2. dwight: HTTPS encryption scrambles data so that if someone intercepts it, it looks like random nonsense. This is because the data is encrypted.
3. michael: How does HTTPS securely share the encryption key? Do they just mail it like a password?
4. dwight: HTTPS uses a public key on the server to encrypt data, and a private key on the server to decrypt it. This is asymmetric encryption.
5. michael: How do the browser and server agree on a secret key? Is it like a game of 20 questions?
6. dwight: Before sending data, the browser and website agree on a secret symmetric encryption key. This key is used to scramble all data exchanged after the handshake.
7. michael: Why is this method secure? Is it like having both a vault and a padlock?
8. dwight: HTTPS uses both symmetric encryption for speed and asymmetric encryption for secure key exchange, combining speed and security.
9. michael: Are there any limitations to HTTPS encryption? Can someone still see what I'm doing?
10. dwight: HTTPS encrypts the data itself but not metadata like URLs, which can still be seen by others on the same Wi-Fi network.
11. michael: So I'm safe from hackers, but not from my roommate? That's what she said!

## S14: How HTTPS encryption works (michael+dwight)

1. michael: I thought HTTPS was just a lockbox only the website could open. Like my mug!
2. dwight: False. It's a mathematical lock, not a physical one. Only the server has the key.
3. michael: So it's like sending a locked mailbox to a friend - only they can open it! That's what she said!
4. dwight: Exactly. The lock uses math that's easy to apply but impossible to reverse. It's asymmetric encryption.
5. michael: Wait, so the browser first asks the server for a digital certificate? Like a passport, but digital!
6. dwight: Yes. It confirms the server is real and not a fake site. Like verifying a passport.
7. michael: So the encryption keys are like the Eiffel Tower made of math, not an actual tower!
8. dwight: Yes. 2048 bits. Makes brute-force attacks take longer than Toby's career.
9. michael: What about my search for 'how to make Dwight cry'? I got 10,000 hits!
10. dwight: Yes. All your data is protected. Including that search.
11. michael: So it's like my mug - once it's locked, nobody can steal the coffee inside! That's what she said!

## S15: How HTTPS encryption works (michael+dwight)

1. michael: So HTTPS is just a fancy way of saying 'this website is secure'? Like, is it a secret club?
2. dwight: No. HTTPS uses encryption to scramble data so intercepted packets appear as nonsensical characters. This prevents eavesdroppers from reading your information.
3. michael: But how do my browser and the website agree on the secret key to scramble and unscramble data?
4. dwight: They perform a TLS handshake - a quick process that happens in milliseconds. They agree on a shared secret key without sending it directly.
5. michael: Wait, so the key is like a password? How do they keep it safe?
6. dwight: Public keys encrypt data, while private keys stored only on the server decrypt it. This ensures only the intended recipient can read the data.
7. michael: What happens if the website's security certificate expires? Does it just... stop working?
8. dwight: Fact: If a certificate expires, browsers may block access. Fact: Using HTTP for internal URLs can also cause mixed-content warnings.
9. michael: Does HTTPS protect me from everything? Like, what if my own computer has malware?
10. dwight: HTTPS protects data in transit from eavesdropping, but it doesn't stop malware on your device.
11. michael: So I can't just trust the lock icon to keep me safe from everything?
12. dwight: Exactly. It's a shield, not a firewall. And you're not the only one who needs to be careful.

## S16: How HTTPS encryption works (michael+dwight)

1. michael: I thought HTTPS was like Morse code for coffee talks.
2. dwight: False. HTTPS is a secret handshake between your browser and a website.
3. dwight: They exchange keys over a public channel, like sharing a password in a crowded room.
4. michael: So the internet uses Morse code to whisper about coffee?
5. dwight: No. They use those keys to scramble data into gibberish, unreadable without the key.
6. michael: Wait, so my coffee orders are being encrypted?!
7. dwight: Over 90 percent of websites use HTTPS. Billions of secrets are exchanged every second.
8. michael: So it's like my World's Best Boss mug - everyone sees it, but only I know the secret inside! That's what she said!
9. dwight: HTTPS is not Morse code. It's encryption using public and private keys.
10. michael: Wait, so I can't even order coffee without secrets?!
11. dwight: You can. But your coffee order is protected from eavesdroppers.

## S17: What is a deadlock (dwight+michael)

1. dwight: I thought a deadlock was a lock that's so old it's dead. Can't open it with a key or a crowbar.
2. michael: No, it's when two processes block each other - like two people holding a door and neither letting go.
3. dwight: So, first, two people try to print the same document at the same time?
4. michael: Exactly! They both wait for the other to release it. Neither can move forward. It's a loop.
5. dwight: In 2021, deadlocks were a common cause of server crashes in cloud computing. That's a lot of broken servers!
6. michael: Right. To avoid it, always use a timeout. Like, if you can't print in 5 minutes, give up and let the system reset.
7. dwight: I once deadlocked a bear with a crowbar. It was a beautiful thing.

## S18: What is a deadlock (dwight+michael)

1. dwight: I thought a deadlock was a lock that got hit by a bear trap and a chainsaw.
2. michael: No, it's when two processes need the same resource and can't move forward, like two people fighting over the last printer at Schrute Farms.
3. dwight: So like when I try to print beet farming manuals and you print your screenplay at the same time?
4. michael: Exactly! The system can't decide who goes first. It's like when I and Toby both tried to use the same coffee machine.
5. dwight: False. That phrase is irrelevant. I once deadlocked a bear. It was...
6. michael: Not relevant. I once caused a server crash by accidentally deadlocking my coffee machine. It was a disaster.
7. dwight: So how do we stop it?
8. michael: Set a timeout! If you don't get the printer in 10 seconds, you let go and try again later. It's like politely waiting your turn.
9. dwight: False. A deadlock is when processes lock each other. I once deadlocked a bear. It was...

## S19: What is a deadlock (dwight+michael)

1. dwight: What is a deadlock?
2. michael: It's when two tasks are waiting for each other to release a resource, like two processes holding a file and neither can move. It's not a real lock, it's a system problem.
3. dwight: How does a deadlock happen?
4. michael: Four conditions must be true at once: mutual exclusion, hold and wait, no preemption, and circular wait. All four together create the deadlock.
5. dwight: Can you give an example?
6. michael: Sure. Process A needs Resource 2, but Process B has it. Process B needs Resource 1, but Process A has it. They're both stuck waiting forever.
7. dwight: How do you fix a deadlock?
8. michael: You can cancel one of the processes. That breaks the loop, but it might lose work. It's like kicking someone out of a dance to get the music going again.
9. dwight: Why should I care about deadlocks?
10. michael: Because they can happen even on your phone! If two apps need the same resource, like the camera, they could freeze. Knowing this helps you avoid system crashes.
11. michael: So next time your phone freezes, maybe it's not just you.

## S20: What is a deadlock (dwight+michael)

1. dwight: Is a deadlock when two programs just stop working?
2. michael: No. A deadlock is when two or more processes block each other, waiting for resources the other holds.
3. dwight: What causes a deadlock?
4. michael: Four conditions must be met: mutual exclusion, hold and wait, no preemption, and circular wait. All four must be true.
5. dwight: So they're just... blocking each other?
6. michael: Exactly. They're stuck in a loop, neither can proceed.
7. dwight: Where do deadlocks happen?
8. michael: They happen in software, but also in real life - like negotiations where both sides wait for the other to act first.
9. dwight: How do we stop them?
10. michael: By breaking one of the four conditions. For example, requiring all resources to be requested upfront.
11. michael: That's what she said.
12. dwight: False.
13. michael: Wait, what?!
14. dwight: That's what I said.

## S21: How garbage collection works (dwight)

1. dwight: Is garbage collection something I have to do manually, like deleting files?
2. dwight: No. Garbage collection is automatic. The JVM handles it without you needing to intervene. It reclaims memory from objects that are no longer reachable.
3. dwight: How does the system know which objects to collect?
4. dwight: The garbage collector identifies live objects by tracing references from GC Roots. These include variables in use, stack frames, and static fields.
5. dwight: What happens after the system finds unreachable objects?
6. dwight: The garbage collector marks them as 'dead' and then sweeps them away. This ensures memory is freed without disrupting the program's active processes.
7. dwight: When does garbage collection actually run?
8. dwight: Garbage collection runs automatically when memory is low. But this can cause noticeable pauses in applications.
9. dwight: How much memory can garbage collection actually free?
10. dwight: Surprisingly, up to 90 percent of memory in a Java app can be reclaimed during a single cycle. That's why efficient memory use is so important.
11. dwight: So if you're not careful, you might end up in a memory dumpster fire.

## S22: How garbage collection works (dwight)

1. dwight: Is garbage collection just deleting unused variables manually?
2. dwight: No. Garbage collection in Java is an automatic process where the JVM identifies and removes objects no longer referenced by the program, freeing up memory.
3. dwight: The JVM tracks all objects in the heap. If an object has no active references, it's considered unreachable and eligible for collection.
4. dwight: Can static fields ever be garbage collected?
5. dwight: No. Static fields are tied to the class loader itself. They never get collected, no matter how much you wish they would.
6. dwight: What happens when garbage collection runs?
7. dwight: Different garbage collectors handle memory in distinct ways. The Serial GC can freeze your app for up to 0.27 seconds.
8. dwight: That's why you don't write code during GC. Ever.
9. dwight: Bears. Beets. Battlestar Galactica.

## S23: How garbage collection works (dwight)

1. dwight: You think garbage collection is like cleaning up after dinner?
2. dwight: False. It's more like a magical janitor that finds stuff you're not using anymore.
3. dwight: You think you can just discard objects? No. The system decides what's 'trash' based on your references.
4. dwight: The system tracks your objects like a bear tracks a scent - no choice, no mercy.
5. dwight: Create an object, use it, then abandon it. That's when the system marks it for 'karate chop' - deletion.
6. dwight: You think you can just ignore it and it will go away? No. It waits for the next sweep.
7. dwight: If you forget to clean up, the program can run out of memory and crash.
8. dwight: Garbage collection isn't perfect. It can be slow, and sometimes it misses stuff.
9. dwight: So next time your app freezes, maybe it's not you - it's the janitor on strike.

## S24: How garbage collection works (dwight)

1. dwight: You think garbage collection is like throwing away trash? Wrong.
2. dwight: It's like a beet field after harvest - objects remain but are no longer cultivated.
3. dwight: You're thinking... a trash can? No, it's more like a forgotten suitcase.
4. dwight: Let me demonstrate with a beet field and a bear.
5. dwight: The garbage collector finds objects no one is using and deletes them to free space.
6. dwight: If you don't clean up, your program runs out of memory and crashes like a bear in a beet field.
7. dwight: False. The garbage collector handles it. Fact: Manual deletion is a novice's mistake.
8. dwight: What about the suitcase in the beet field?
9. dwight: If no one holds a reference to an object, it's like a suitcase with no handles - no one can pick it up.
10. dwight: The garbage collector steps in and takes it away, freeing up space.
11. dwight: So next time your app freezes, thank me. Or the garbage collector. Either way, it's not your fault.
