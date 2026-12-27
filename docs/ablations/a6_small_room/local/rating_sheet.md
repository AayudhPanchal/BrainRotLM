# Blind rating sheet: a6_small_room (local)

Rate each script 1-5 in ratings.csv: **funny** (would you keep watching?) and **makes_sense** (does each line follow, and is it clear?). Do not open blind_key.json first.

## S01: Binary search (michael+dwight)

1. michael: What even is binary search?
2. dwight: It's a search method that only works if the list is sorted from smallest to largest. Without order, it falls apart.
3. michael: How does it actually find the target?
4. dwight: You check the middle element. If it's not the target, you eliminate half the list and repeat the process.
5. michael: Why is this better than just checking every item?
6. dwight: Because each step cuts the problem in half. A billion items only take about 30 steps - O of log N time.
7. michael: How does this compare to checking every item one by one?
8. dwight: Linear search checks every element, which is way slower for big datasets. Binary search is way more efficient.
9. michael: What happens if you try it on an unsorted list?
10. dwight: It breaks. The algorithm assumes order, so without it, you'll get the wrong answer or never find the target.
11. michael: So I was right about the chop, but wrong about the list?
12. dwight: That's not how it works. You can't just chop your way to the answer without order.

## S02: Binary search (michael+dwight)

1. michael: Is binary search just a fancy way to guess the answer?
2. dwight: No, it requires the input array to be sorted in ascending order. If it's not sorted, the whole thing falls apart.
3. michael: How does it decide which part of the array to check next?
4. dwight: It compares the target value to the middle element of the current search range. If the target is smaller, it focuses on the left half; if larger, the right half.
5. michael: Why is it so much faster than checking every item?
6. dwight: Each step eliminates half the remaining elements, narrowing the search space exponentially. This means it runs in O of log n time, which is way faster for large datasets.
7. michael: What happens if the array isn't sorted?
8. dwight: The algorithm breaks entirely. Binary search depends on the sorted order to eliminate half the data each time.
9. michael: Why does this matter in real life?
10. dwight: For a list of 1 billion items, it needs at most 30 comparisons. It's also foundational for solving advanced problems like rotated array searches.
11. michael: So I can't just throw any old array at it?
12. dwight: No. You have to sort it first. Otherwise, it's like trying to find a needle in a haystack... that's also on fire.

## S03: Binary search (michael+dwight)

1. michael: Binary search is when you have two people search separately.
2. dwight: It's a method for finding items in a sorted list. You don't need people.
3. michael: So how do they split the work?
4. dwight: You compare the target to the middle element. If it's smaller, you focus on the left half.
5. michael: Then what if the target isn't there?
6. dwight: You divide the search in half each time, like cutting a cake. It gets smaller fast.
7. michael: Why is that better?
8. dwight: It's faster than checking every item. You save time by eliminating half each time.
9. michael: So I need two people to split the work?
10. dwight: False. It's about dividing the list, not people.

## S04: Binary search (michael+dwight)

1. michael: I'll just ask two people. Done.
2. dwight: No. It's a method that halves the search space each time. Fact: it compares the middle element.
3. michael: So I split the group in two? Like karate?
4. dwight: No. You split the list in half, then half again. Fact: each step cuts the search space in half.
5. michael: Why not just ask everyone? It's faster.
6. dwight: No. It's logarithmic time. Fact: 30 steps for a billion items. You'd need a billion steps otherwise.
7. michael: But what if the list isn't sorted? I'll sort it first!
8. dwight: No. It requires a sorted list. Fact: it fails on unsorted data. You must sort first.
9. michael: I knew it all along. Binary search is just two people... and a World's Best Boss mug.

## S05: How hash tables work (michael+dwight)

1. michael: What's a hash table? Is it just a fancy array?
2. dwight: It's a phone book where names point to numbers, but it uses a hash function to map keys to indexes. But it's not just a fancy array - collisions happen.
3. michael: So how does the hash function work? Does it just pick a random number?
4. dwight: No. It converts the key into an index. But collisions happen when different keys map to the same one.
5. michael: What happens when two keys hash to the same index? Do we just overwrite the data?
6. dwight: No. We use chaining or probing. And the key is stored with the value so we can find it later.
7. michael: But how does the hash table actually store all this data? Is it just a big array?
8. dwight: Yes. It's an array. The hash function decides where to put each key-value pair.
9. michael: Why bother with all this? What's the point of a hash table?
10. dwight: They're fast - O of 1 average time. But if you fill it too much, performance drops. You're welcome.
11. michael: So I was right about the array, but wrong about the chaos?
12. dwight: You were right about the array. But you were wrong about the chaos. You're welcome.

## S06: How hash tables work (michael+dwight)

1. michael: What is a hash table? Is it like a boss who hashes out the details?
2. dwight: It's like a dictionary that maps names to phone numbers. It stores data as key-value pairs.
3. michael: How does the hash function work? Is it like a boss who hashes out the details?
4. dwight: It takes a key like 'John' and turns it into an array index like 3. That's where the value is stored.
5. michael: What if two keys go to the same index? Is it like when I accidentally call Jan instead of Jan?
6. dwight: False. That's a collision. It happens when different keys hash to the same index. It's unavoidable.
7. michael: How do you fix it? Is it like when I fix my coffee by adding more sugar?
8. dwight: You use chaining or open addressing. Chaining adds a linked list to the index. Open addressing finds the next available spot.
9. michael: Why are they useful? Are they like the fastest boss in Scranton?
10. dwight: They let you look up data in O of 1 time. It's almost instant. That's why they're in databases and Java.
11. michael: Wait, I've been using hash tables my whole life and I never knew it?!
12. dwight: That's not how it works. You're just lucky the system didn't crash.

## S07: How hash tables work (michael+dwight)

1. michael: I thought a hash table was a place to store hash browns.
2. dwight: False. It's an array that maps keys to values using a hash function. Like a recipe for finding things.
3. michael: So the hash function is like a recipe for cooking hash browns?
4. dwight: Fact: It's a math formula that turns any key into a number. Even your name becomes a number.
5. michael: What if two people have the same hash? Like two hash browns?
6. dwight: Collisions happen. We use chaining - like a buffet line - to handle them.
7. michael: Why not just use a list instead of this hash thing?
8. dwight: Because lookups are O of 1. You don't want to search through a list of beet harvests.
9. michael: I'll hash browns in my hash table. Jan's recipe is 42.

## S08: How hash tables work (michael+dwight)

1. michael: I thought a hash table was a place where you hash food.
2. dwight: It's a data structure. You don't eat it. It's for storing data, not cooking it.
3. michael: So how does the hash process the food?
4. dwight: A hash function turns keys into indexes, like a recipe for a storage spot. It maps keys to specific locations.
5. michael: What if two recipes make the same dish? Collision?
6. dwight: Yes. They use chains or probes to avoid fights over the same spot. It's like parking in a crowded lot.
7. michael: Why care about speed if it's just food?
8. dwight: It's O of 1 time. No waiting for your hash browns to cook. Lookups are instant.
9. michael: I'll take a side of O of 1 hash browns, please.

## S09: The TCP three-way handshake (dwight)

1. dwight: I thought it was when two people shake hands three times.
2. dwight: It's a process between devices, not people. False.
3. dwight: So how does the handshake work step by step?
4. dwight: First, the client sends a SYN to the server. Question: Ready?
5. dwight: What if the server doesn't respond?
6. dwight: The server sends SYN-ACK to confirm. Fact: Sequence numbers matter.
7. dwight: Why not just send data directly?
8. dwight: To ensure both sides are ready. False. No data without this.
9. dwight: Next time you shake hands, remember: three steps, or it's a TCP error.

## S10: The TCP three-way handshake (dwight)

1. dwight: What is the TCP three-way handshake?
2. dwight: It's how a client and server agree to talk. Three messages: SYN, SYN-ACK, and ACK. No more, no less. It's not a dance, it's a deal.
3. dwight: How does the handshake work step by step?
4. dwight: The client says, "Hey, I want to talk." The server says, "I'm ready." The client says, "Got it." That's it. No fancy moves, just three steps.
5. dwight: Why is this process important for data transfer?
6. dwight: Because it sets the rules. Both sides agree on where the data starts, and that they're both ready. Otherwise, your cat video would be a jumble of nonsense.
7. dwight: Is the handshake only used to start a connection?
8. dwight: No. It's also used to end one. You don't just walk away from a conversation. You say goodbye properly. Otherwise, you're just a ghost on the internet.
9. dwight: How does this relate to TCP's overall design?
10. dwight: Because TCP is all about reliability. If you're going to send data, you better make sure both sides are on the same page. Otherwise, you're just sending smoke signals.

## S11: The TCP three-way handshake (dwight)

1. dwight: I shook hands with the server. It didn't work.
2. dwight: False. It's not a physical handshake. It's SYN, SYN-ACK, ACK.
3. dwight: So SYN is like a fist bump? I've done that.
4. dwight: No. SYN means 'synchronize.' The server replies with SYN-ACK.
5. dwight: Why not just send data? Why the dance?
6. dwight: Sequence numbers prevent chaos. Imagine beets arriving out of order.
7. dwight: Can I use this to fight bears? I've fought bears.
8. dwight: No. It's for data. But I'll teach you karate next.
9. dwight: I'll shake your hand... with a SYN packet.

## S12: The TCP three-way handshake (dwight)

1. dwight: What is the TCP three-way handshake?
2. dwight: It's a process to establish a reliable connection between a client and server before sending data.
3. dwight: The name comes from the three messages exchanged: SYN, SYN-ACK, and ACK.
4. dwight: Even though it's called 'three-way,' it only uses three messages total.
5. dwight: How does the handshake work step by step?
6. dwight: First, the client sends a SYN Synchronize message.
7. dwight: The server replies with SYN-ACK Synchronize-Acknowledge.
8. dwight: Finally, the client sends an ACK Acknowledge to confirm.
9. dwight: This ensures both sides agree on the connection rules.
10. dwight: Why are these three steps necessary?
11. dwight: The steps synchronize initial sequence numbers so data arrives in the correct order.
12. dwight: They also confirm both the client and server are ready to send and receive data without errors.
13. dwight: What's a common mistake people make about this process?
14. dwight: Many assume the handshake only needs two steps, missing the final ACK confirmation.
15. dwight: This would leave the connection incomplete and unreliable.
16. dwight: Where in the network stack does this happen?
17. dwight: The handshake occurs at the transport layer before data is passed to the Internet layer.
18. dwight: This ensures reliability before routing begins.
19. dwight: So, if you skip a step, you're just asking for trouble.

## S13: How HTTPS encryption works (michael+dwight)

1. michael: HTTPS is just a secure room where data lives.
2. dwight: No. It's scrambling data with keys. You can't store data in a room and call it secure.
3. michael: So how does the secure room lock things?
4. dwight: Public keys encrypt, private keys decrypt. You can't just lock things with a room.
5. michael: What if the room's door breaks?
6. dwight: They switch to faster symmetric encryption. Rooms don't have 'doors' in this context.
7. michael: Why not just build a bigger secure room?
8. dwight: Intercepted data looks like random characters. Rooms don't make data nonsensical.
9. michael: Secure room? I'll build a vault. With beets.

## S14: How HTTPS encryption works (michael+dwight)

1. michael: I thought HTTPS was a secure envelope. I carry one everywhere.
2. dwight: It's encryption between your browser and the server. Not a bag.
3. michael: So how does the envelope lock itself?
4. dwight: They exchange keys in a TLS handshake. No physical lock. Public keys encrypt, private keys decrypt.
5. michael: What if someone steals the envelope?
6. dwight: Public keys lock data, private keys unlock it. Not a physical thing. Only the server has the private key.
7. michael: Does it need a special postal code?
8. dwight: It uses port 443. Not a zip code. That's the standard for secure traffic.
9. michael: I'll just carry my envelope. It's secure. Probably.

## S15: How HTTPS encryption works (michael+dwight)

1. michael: HTTPS? Why does it have an 'S'? Is it like... a secure snake?
2. dwight: HTTPS is HTTP with TLS encryption. The 'S' stands for 'Secure.' It protects your data from eavesdroppers.
3. michael: So TLS is like... a secret handshake with keys? Like karate?
4. dwight: TLS uses asymmetric encryption. A public key is shared, a private key stays secret. They exchange a session key for secure data transfer.
5. michael: So the handshake proves the website is real? Like I'm dating someone and they show me their ID?
6. dwight: The browser verifies the certificate. Then it generates a session key, encrypts it with the public key, and only the private key can decrypt it.
7. michael: So if I'm on a coffee shop Wi-Fi, no one can read my password? What if they have a supercomputer?
8. dwight: Without HTTPS, data is unencrypted. HTTPS makes it unreadable to anyone without the private key. Even a supercomputer can't crack it without that key.
9. michael: So HTTPS doesn't protect everything? What if the server is hacked? Then I'm just a sitting duck!
10. dwight: HTTPS only protects data in transit. It doesn't secure data stored on servers or your own device. A hacker with server access can still see stored data.
11. michael: So I should never trust a website without the green lock? Even if it's my bank?
12. dwight: Exactly. If the lock isn't there, your data is exposed. But even with the lock, you must also protect your device and the server.

## S16: How HTTPS encryption works (michael+dwight)

1. michael: What even is HTTPS? Is it like a secret tunnel with a lock?
2. dwight: Exactly. HTTPS is a secret tunnel using TLS to scramble data. It happens on port 443, while HTTP uses port 80 - which is not secure.
3. michael: How does this secret tunnel even work? Is it like a secret handshake?
4. dwight: Yes. They exchange cryptographic keys to create a secure session. It's like agreeing on a secret code before sending messages.
5. michael: How do they exchange keys without someone stealing them? Is it like a lock and key?
6. dwight: Exactly. The server shares a public key, like a lock. Your browser uses it to create a secret symmetric key that only the server can unlock. This encrypts all data quickly.
7. michael: What stops someone from pretending to be the real website? Is it like a passport?
8. dwight: Yes. SSL/TLS certificates are like digital passports. If the certificate doesn't match, your browser warns you - so you know you're not talking to a fake site.
9. michael: Does HTTPS make everything 100 percent safe? Is it like a magic shield?
10. dwight: Not quite. HTTPS protects data in transit, but it doesn't fix problems on the website itself. If the site is hacked, your data could still be at risk.
11. michael: Wait, what about public Wi-Fi? Is it like a coffee shop trap?
12. dwight: HTTPS keeps your data safe on unsecured networks. Without it, hackers could snoop on your login details. But it's just one layer of defense.
13. michael: So HTTPS is like my World's Best Boss mug - it keeps things safe, but only if you use it right!
14. dwight: False. It's not a mug. It's a secure tunnel. But you were close. I'll let you keep your mug.

## S17: What is a deadlock (michael+dwight)

1. michael: Deadlock is like a door lock. I use it to keep my office safe.
2. dwight: No. It's when two programs block each other, waiting for resources.
3. michael: So like two locks fighting?
4. dwight: Four conditions must be met: mutual exclusion, hold and wait, no preemption, circular wait.
5. michael: How do you fix it?
6. dwight: Kill one process. It's like ending a task. You break the cycle.
7. michael: But why not just unlock them?
8. dwight: It's a chicken-and-egg problem. They both wait. Neither can proceed.
9. michael: I'll just install a deadlock on my desk. Problem solved.

## S18: What is a deadlock (michael+dwight)

1. michael: What is a deadlock? Is it like when you can't leave a room because the door is locked?
2. dwight: A deadlock happens when two or more processes block each other, each waiting for a resource the other is holding.
3. michael: So what causes a deadlock? Is it like when I try to pick up my coffee and Jan tries to pick up mine?
4. dwight: Four conditions must be true: mutual exclusion, hold and wait, no preemption, and circular wait.
5. michael: Can you give an example? Like if I take the stapler and Jan takes the coffee, and we both need the other's item?
6. dwight: Exactly. Process A holds Resource 1 and needs Resource 2. Process B holds Resource 2 and needs Resource 1. They both wait forever.
7. michael: How do systems handle deadlocks? Do they just let them sit there forever?
8. dwight: No. Systems use prevention, avoidance, detection, or recovery to break deadlocks.
9. michael: How can we prevent deadlocks? I knew this was about me and Jan!
10. dwight: Deadlock prevention ensures at least one of the four conditions is avoided. Like letting processes request all resources at once.
11. michael: So I should just ask for both the coffee and the stapler before I start my day!
12. dwight: Yes. Otherwise, you'll be stuck in a deadlock with Jan for the rest of eternity.

## S19: What is a deadlock (michael+dwight)

1. michael: Is a deadlock when a computer just freezes up?
2. dwight: No, a deadlock is when two or more processes block each other by waiting for resources held by the other.
3. michael: So how does that actually happen?
4. dwight: It happens when processes hold one resource and wait for another.
5. dwight: Like if Process A has Resource 1 and needs Resource 2, while Process B has Resource 2 and needs Resource 1.
6. michael: What makes this situation impossible to resolve?
7. dwight: Four conditions must be true: mutual exclusion, hold and wait, no preemption, and circular wait.
8. michael: Can we stop this from happening?
9. dwight: Yes, by ensuring at least one of those four conditions never occurs.
10. dwight: For example, if processes can't hold resources while waiting, or if resources can be taken away.
11. michael: Why does this matter in real life?
12. dwight: Deadlocks are common in systems with many processes sharing resources. In fact, 70 percent of crashes in these systems involve deadlocks.
13. michael: I knew it all along. I'm like a deadlock resolver. I break the cycle.
14. dwight: You're not a deadlock resolver. You're a deadlock creator. Just like that time you blocked the printer with your coffee mug.

## S20: What is a deadlock (michael+dwight)

1. michael: I thought a deadlock was a deadbolt for doors.
2. dwight: False. It's when two programs block each other, like a chicken and egg.
3. michael: So how does it work like a deadbolt?
4. dwight: Four conditions must all be true: mutual exclusion, hold and wait, no preemption, and circular wait.
5. michael: Why is that a problem, like a stuck deadbolt?
6. dwight: You break one condition to prevent it, like taking a key or limiting resource access.
7. michael: Is it common, like deadbolts on every door?
8. dwight: It's like two programs stuck in a loop, never ending. It happens in multi-threaded systems all the time.
9. michael: I'll just install a deadbolt. Problem solved.

## S21: How garbage collection works (dwight)

1. dwight: I hired a janitor. He left my coffee cup.
2. dwight: False. Garbage collection isn't a person. It's a system that reclaims memory from unused objects.
3. dwight: So how does the janitor know what's trash?
4. dwight: Objects with no references are 'garbage.' The system tracks them like a spreadsheet.
5. dwight: Why not just throw everything away manually?
6. dwight: Manual memory management causes leaks. Garbage collection automates it.
7. dwight: Can I fire the janitor and do it myself?
8. dwight: False. The system runs automatically. You'd need a PhD in karate to stop it.
9. dwight: I'll just hire a better janitor.

## S22: How garbage collection works (dwight)

1. dwight: I saw a janitor emptying a trash can. That's garbage collection.
2. dwight: False. It's the JVM reclaiming memory, not a janitor. Fact: Garbage collection is automatic.
3. dwight: So does it just throw away unused objects like a trash can?
4. dwight: False. It marks live objects first, then sweeps dead ones. Fact: GC works in steps.
5. dwight: What if memory gets fragmented like a bear trap?
6. dwight: False. Compaction rearranges objects to prevent that. Fact: Fragmentation is mitigated by compaction.
7. dwight: Can't I just delete objects manually like a sheriff?
8. dwight: False. The Serial GC freezes your app anyway. Fact: It uses one thread.
9. dwight: I'll hire a janitor. But first, let me compact this memory.

## S23: How garbage collection works (dwight)

1. dwight: Is garbage collection just throwing away trash?
2. dwight: No. Garbage collection automatically reclaims memory from unreachable objects.
3. dwight: It tracks references in the heap to find unreachable objects.
4. dwight: Why is garbage collection complex in Java?
5. dwight: Because it adapts to different situations, like varying memory demands and application behavior.
6. dwight: Can static fields affect garbage collection?
7. dwight: Yes. Static fields can prevent objects from being garbage collected unless the class is unloaded.
8. dwight: How does garbage collection start identifying live objects?
9. dwight: It starts from GC Roots, which are starting points for identifying live objects.
10. dwight: So the next time you think your app is just throwing away trash...
11. dwight: It's actually doing a complex dance with references and memory.

## S24: How garbage collection works (dwight)

1. dwight: What is garbage collection?
2. dwight: Garbage Collection is Java's automatic way of cleaning up memory by removing objects that are no longer needed.
3. dwight: It focuses on the 'heap' memory where objects live. This process prevents memory leaks but isn't perfect.
4. dwight: How does GC know what to collect?
5. dwight: GC starts from 'GC Roots' - like static variables and active threads - and traces all references.
6. dwight: Anything not reachable from these roots is considered garbage.
7. dwight: What happens after GC identifies live objects?
8. dwight: GC marks all live objects so they stay and then sweeps away unmarked objects, freeing their memory.
9. dwight: This two-step process ensures only unused memory is reclaimed.
10. dwight: Why does GC sometimes freeze the app?
11. dwight: Some GC algorithms, like the Serial Garbage Collector, pause all app threads during collection because they use a single thread.
12. dwight: This can cause noticeable delays, especially with large heaps.
13. dwight: Why is understanding GC important for developers?
14. dwight: GC is complex and adapts to different workloads, but this complexity means developers must still avoid memory leaks and manage object lifetimes.
15. dwight: Tools like Visual Studio Diagnostic Tools can help track GC behavior.
16. dwight: You're thinking... why not just delete everything? But that's not how memory works. It's like cleaning a room - only throw away what's not being used. Otherwise, you end up with a mess.
