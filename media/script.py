"""Narration script, scene timing and speakers for the public video (single source of truth)."""
TEAM = {'Slav': 'Slav Stefanov · football expert', 'Santosh': 'Santosh Singh · analysis & models',
        'Marc': 'Marc Cabañas · coordination & visuals'}
# (seconds, speakers on screen, eyebrow, headline, [(speaker, line), ...])
SCENES = [
    (15, ['Slav', 'Santosh', 'Marc'], 'FOOTBALL 4EVER', 'Can a computer see the next 40 seconds of football?',
     [('Slav', 'Every football fan has shouted “he’s going to lose it!” a second before it happens.'),
      ('Santosh', 'We asked: can a computer see the next forty seconds coming?'),
      ('Marc', 'We’re Football 4Ever: Slav, Santosh, and me, Marc.')]),
    (15, ['Marc'], 'THE CHALLENGE', 'Freeze a match. Predict the next 40 seconds.',
     [('Marc', 'Our challenge: freeze a match and predict the next forty seconds. Who will have the ball? Who will control the space? Will there be a shot or a foul? And does running harder buy more space?')]),
    (15, ['Slav'], 'THE DATA', 'Every player and the ball, 25 times a second',
     [('Slav', 'This is real tracking data from a German league match, Köln against Bayern: every player and the ball, twenty-five times a second. Red is Köln, blue is Bayern.')]),
    (20, ['Santosh'], 'SPACE', 'Each blade of grass goes to the player who reaches it first',
     [('Santosh', 'Now give every blade of grass to the player who can reach it first. That is each team’s space. Right now, Bayern own about seventy percent of the pitch. Space is what coaches really fight over.')]),
    (25, ['Santosh'], 'THE FORECAST', 'We freeze the match and ask: what happens next?',
     [('Santosh', 'We freeze the match and ask our model what happens next. It has never seen this match. Green is its forecast for Köln’s share of the pitch, white is what really happened. Köln win the ball, push up, and the forecast sees their space growing. Overall, it makes about a fifth fewer mistakes than guessing that nothing changes.')]),
    (19, ['Marc'], 'THE BALL', 'Who will have the ball?',
     [('Marc', 'Who will have the ball? Earlier in this match, the model saw Köln about to lose it and called the turnover within four seconds; “same team keeps it” got almost every frame wrong. Further ahead, the team on the ball keeps it six times in ten.')]),
    (19, ['Slav'], 'WHERE IT IS LOST', 'Pressure and position decide the next touch',
     [('Slav', 'So where do teams lose it? Within five seconds: one time in five in their own third, one time in two near the opponent’s goal. Put two opponents close to the ball, and it is one in two again.')]),
    (16, ['Santosh'], 'THE SURPRISE', 'Winning the ball does not win space, at first',
     [('Santosh', 'Our favourite surprise: the moment a team wins the ball, it owns less space, not more. It was still set up to defend. It takes about eight seconds to spread out again.')]),
    (17, ['Marc'], 'SHOTS, FOULS AND EFFORT', 'Shots, fouls, and what effort buys',
     [('Marc', 'Shots and fouls get a probability too. Even with four attackers in the box, a shot follows four times in ten, so the winning call is no. And running harder? It never bought extra space. Being in the right place does.')]),
    (14, ['Slav', 'Santosh', 'Marc'], 'WHAT IT MEANS', 'Forty seconds ahead, every second forecast.',
     [('Slav', 'For coaches: press together, and press fast.'),
      ('Santosh', 'For analysts: watch the eight seconds after every turnover.'),
      ('Marc', 'And for fans: a live bar showing who is about to take over the pitch.'),
      ('All', 'Football 4Ever!')]),
]
STARTS = [sum(s[0] for s in SCENES[:i]) for i in range(len(SCENES))]
TOTAL = sum(s[0] for s in SCENES)


def words(t):
    import re
    return len(re.findall(r"[\w’']+", t))


def captions():
    """(start, end, speaker, text) chunks of about 12 words, each line sharing its scene in proportion to its words."""
    out = []
    for (dur, _, _, _, lines), t0 in zip(SCENES, STARTS):
        tot = sum(words(l) for _, l in lines); t = t0 + 0.3
        for sp, l in lines:
            d = (dur - 0.6) * words(l) / tot
            ws = l.split(); chunks = [' '.join(ws[i:i + 12]) for i in range(0, len(ws), 12)]
            for c in chunks:
                cd = d * len(c.split()) / len(ws)
                out.append((t, t + cd - 0.05, sp, c)); t += cd
    return out


def srt(path):
    """Captions: each line gets a share of its scene proportional to its word count."""
    def ts(x):
        ms = int(round(x * 1000)); return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}'
    out, n = [], 1
    for (dur, _, _, _, lines), t0 in zip(SCENES, STARTS):
        tot = sum(words(l) for _, l in lines); t = t0 + 0.3
        for sp, l in lines:
            d = (dur - 0.6) * words(l) / tot
            # split long lines into caption chunks of ~12 words
            ws = l.split(); chunks = [' '.join(ws[i:i + 12]) for i in range(0, len(ws), 12)]
            for c in chunks:
                cd = d * len(c.split()) / len(ws)
                out.append(f'{n}\n{ts(t)} --> {ts(t + cd - 0.05)}\n{sp.upper()}: {c}\n'); n += 1; t += cd
    open(path, 'w').write('\n'.join(out))


if __name__ == '__main__':
    tw = sum(words(l) for s in SCENES for _, l in s[4])
    print('total', TOTAL, 's', tw, 'words', round(tw / TOTAL, 2), 'w/s')
    for s, t0 in zip(SCENES, STARTS):
        w = sum(words(l) for _, l in s[4]); print(f'{t0:4d}s {s[0]:3d}s {w:3d}w {w / s[0]:.2f} w/s {s[2]}')
    for n in TEAM:
        print(n, sum(1 for s in SCENES if n in s[1]), 'scenes')
