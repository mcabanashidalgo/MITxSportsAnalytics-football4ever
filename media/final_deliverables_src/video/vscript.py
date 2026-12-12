"""Public video - narration, speakers and timing (3:00 total)."""
SCENES = [
 # (seconds, scene key, on-screen kicker, [(speaker, line)])
 (12, 'cold', 'LIVE · DÜSSELDORF v KAISERSLAUTERN', [
   ('Slav', 'Every fan knows the feeling: you can sense a goal coming, or a ball about to be lost. We wanted to know if a computer can feel it too.')]),
 (18, 'squad', 'THE SQUAD', [
   ('Slav', 'I’m Slav, the football brain of the team.'),
   ('Santosh', 'I’m Santosh, I build the models.'),
   ('Marc', 'And I’m Marc, I turn it all into pictures. We met in this class, and over the term one question kept growing: first effort, then prediction, now the next forty seconds.')]),
 (16, 'feed', 'THE DATA', [
   ('Santosh', 'Cameras in the stadium record every player and the ball, twenty-five times a second. Six league matches gave us over eleven million positions.')]),
 (20, 'space', 'SPACE', [
   ('Marc', 'Now give every blade of grass to the player who can reach it first. Add up a team’s patches and you get its share of the pitch: its space. Watch it swing as the ball moves.')]),
 (20, 'turnovers', 'POSSESSION', [
   ('Slav', 'The ball changes hands every twelve seconds. In your own third, a team loses it within five seconds one time in five. In the final third, or with two opponents around you, it is a coin flip.')]),
 (32, 'forecast', 'THE FORECAST', [
   ('Santosh', 'Here is a moment our model never saw. Kaiserslautern have the ball. We freeze the match: this is everything the model knows. It says Düsseldorf will win it straight away, and keep it. Now play on. Düsseldorf win it a second later and keep it. Kaiserslautern drop back, and Düsseldorf’s space shrinks, just as forecast. Almost nine frames in ten right; “nothing changes” got almost none.')]),
 (18, 'regain', 'AFTER THE REGAIN', [
   ('Slav', 'The surprise? Right after winning the ball, a team owns the least space of all. It needs about nine seconds to spread out. That is the moment to counter-press.')]),
 (20, 'danger', 'SHOTS, FOULS, EFFORT', [
   ('Marc', 'Danger is readable: four attackers in the box and a shot follows four times in ten. But never more often than not. And running harder? Six ways of measuring effort, no extra space. Position beats effort.')]),
 (24, 'talk', 'TEAM TALK', [
   ('Slav', 'So: press together, and fast.'),
   ('Santosh', 'Watch the seconds after every regain.'),
   ('Marc', 'And train where players stand, not just how much they run. We’re Football 4Ever.'),
   ('All', 'Thanks for watching!')]),
]
TOTAL = sum(s[0] for s in SCENES)
STARTS = [sum(s[0] for s in SCENES[:i]) for i in range(len(SCENES))]
FPS, W, H = 30, 1920, 1080
TEAM = {'Slav': ('Slav Stefanov', 'Football lead', '#E63B60'), 'Santosh': ('Santosh Singh', 'Modelling lead', '#2EC4F1'),
        'Marc': ('Marc Cabañas', 'Pipeline & visuals', '#B6F24A')}


def timeline(i):
    """(start, end, speaker, line) within scene i, split by word count."""
    d, _, _, lines = SCENES[i]; words = [len(l.split()) for _, l in lines]; tot = sum(words)
    t, out = 0.4, []
    span = d - 0.9
    for (sp, l), w in zip(lines, words):
        dt = span * w / tot; out.append((t, t + dt, sp, l)); t += dt
    return out


if __name__ == '__main__':
    tw = 0
    for i, (d, k, kick, lines) in enumerate(SCENES):
        w = sum(len(l.split()) for _, l in lines); tw += w
        print(f'{i + 1:2d} {k:10s} {d:3d}s  {w:3d} words  {w / d:.2f} w/s  {[s for s, _ in lines]}')
    print('TOTAL', TOTAL, 's', tw, 'words', round(tw / TOTAL, 2), 'w/s')
