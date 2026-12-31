#include <juce_audio_utils/juce_audio_utils.h>
#include "BinaryData.h"

struct Chord { int n[8] {}; int size = 0, root = 0; };
struct Note { int num; double start, end; float vel; };
struct Bar { Note e[128]; int size = 0; void add(int n, double a, double b, float v = 0.8f) { if (size < 128) e[size++] = {n, a, b, v}; } };
static const char* noteNames[] = {"C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"};

struct Quality { const char* name; int size, iv[6]; };
static const Quality qualities[] = {{"",3,{0,4,7}}, {"m",3,{0,3,7}}, {"7",4,{0,4,7,10}}, {"maj7",4,{0,4,7,11}}, {"m7",4,{0,3,7,10}},
    {"dim",3,{0,3,6}}, {"m7b5",4,{0,3,6,10}}, {"dim7",4,{0,3,6,9}}, {"aug",3,{0,4,8}}, {"sus2",3,{0,2,7}}, {"sus4",3,{0,5,7}},
    {"add9",4,{0,4,7,14}}, {"6",4,{0,4,7,9}}, {"m6",4,{0,3,7,9}}, {"9",5,{0,4,7,10,14}},
    {"maj9",5,{0,4,7,11,14}}, {"m9",5,{0,3,7,10,14}}, {"11",6,{0,4,7,10,14,17}}, {"m11",6,{0,3,7,10,14,17}}, {"13",6,{0,4,7,10,14,21}},
    {"maj13",6,{0,4,7,11,14,21}}, {"7b9",5,{0,4,7,10,13}}, {"7#9",5,{0,4,7,10,15}}, {"7#5",4,{0,4,8,10}}, {"7b5",4,{0,4,6,10}}};

// "Bb7" or "F#m7b5" -> root * 32 + quality, or -1 if not understood
static int parseChord(juce::String t) {
    t = t.trim();
    int bass = 0;
    if (const int sl = t.indexOfChar('/'); sl >= 0) {
        const int b = parseChord(t.substring(sl + 1));
        if (b < 0 || b % 32 != 0) return -1;
        bass = b / 32 + 1;
        t = t.substring(0, sl);
    }
    if (t.isEmpty()) return -1;
    int root = juce::String("C D EF G A B").indexOfChar(t[0]), cut = 1;
    if (root < 0 || t[0] == ' ') return -1;
    if (t[1] == '#') { ++root; ++cut; } else if (t[1] == 'b') { root += 11; ++cut; }
    const auto q = t.substring(cut);
    for (int i = 0; i < juce::numElementsInArray(qualities); ++i) if (q == qualities[i].name) return bass * 384 + (root % 12) * 32 + i;
    return -1;
}

// moods that always use 7th chords
static bool jazzy(int mood) { static const bool j[] = {0,0,1,1,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0}; return mood >= 0 && mood < 29 && j[mood]; }

class Processor : public juce::AudioProcessor {
public:
    std::atomic<int> key {0}, minor {0}, mood {0}, sevenths {0}, pattern {0}, len[3], custom[24], beats[24], degree[24], type[24], inv[24], cur {0}, song {0}, drums {1}, bassSound {5}, melSound {0};
    std::atomic<double> barLen {4.0}, lastBpm {120.0}, userBpm {0.0};   // userBpm 0 = not typed yet
    std::atomic<bool> click {false}, hostSync {false}, drumsOnly {false};
    std::atomic<int> nowBar {-1};
    std::atomic<bool> rewind {false};
    std::atomic<int> hat {1};
    std::atomic<float> progress {0.0f};
    std::atomic<float> cx[4] {{0.5f}, {0.5f}, {0.5f}, {0.5f}}, space[4] {{0.15f}, {0.0f}, {0.2f}, {0.05f}},
        toneAmt[4] {{1.0f}, {1.0f}, {1.0f}, {1.0f}}, drive[4] {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
    std::atomic<int> sound {1}, bassPat {1}, melPat {1}, seed {1};
    std::atomic<float> vol[4] {{0.8f}, {0.8f}, {0.8f}, {0.8f}};
    std::vector<juce::MemoryBlock> undos, redos;
    juce::String lyric[24];
    // 0 = built-in synth, 1..12 = sample, one choice each for kick, snare and hat
    std::atomic<int> piece[3] {{1}, {2}, {3}}, audition {0};
    juce::AudioBuffer<float> samples[3];
    double sampleRates[3] {};
    void loadSamples() {
        const std::pair<const char*, int> files[] = {{BinaryData::kick_wav, BinaryData::kick_wavSize}, {BinaryData::snare_wav, BinaryData::snare_wavSize}, {BinaryData::closehh_wav, BinaryData::closehh_wavSize}};
        juce::WavAudioFormat wav;
        for (int i = 0; i < 3; ++i)
            if (std::unique_ptr<juce::AudioFormatReader> r {wav.createReaderFor(new juce::MemoryInputStream(files[i].first, (size_t) files[i].second, false), true)}) {
                samples[i].setSize((int) r->numChannels, (int) r->lengthInSamples);
                r->read(&samples[i], 0, (int) r->lengthInSamples, 0, true, true);
                sampleRates[i] = r->sampleRate;
            }
    }
    static int pieceOf(int note) { return note == 36 ? 0 : note == 38 || note == 37 ? 1 : note == 42 ? 2 : -1; }   // -1 = synth only
    float hit(int note, double age, bool& done) {
        const int kit = pieceOf(note), s = kit < 0 ? -1 : piece[kit].load() - 1;
        if (s < 0) { done = age > (note == 49 ? 1.5 : 0.6); return drum(note, age); }
        const int k = (int) (age * sampleRates[s]);
        done = k >= samples[s].getNumSamples();
        if (done) return 0.0f;
        float v = 0;
        for (int ch = 0; ch < samples[s].getNumChannels(); ++ch) v += samples[s].getSample(ch, k);
        return 2.0f * v / (float) samples[s].getNumChannels();
    }
    // hand-edited bars: melody in eighths (0 = rest), drums one bit per sixteenth
    std::atomic<int> mel[24][16] {}, melOn[24] {}, drumOn[24] {};
    std::atomic<juce::uint32> hits[24][3] {};
    void clearEdits(int i) { melOn[i] = 0; drumOn[i] = 0; }
    // Change key and move typed chords and hand-edited melodies along with it
    void setKey(int k) {
        const int up = (k - key.load() + 12) % 12, shift = up > 6 ? up - 12 : up;
        key = k;
        for (int i = 0; i < 24; ++i) {
            if (const int u = custom[i]; u >= 0) {
                const int bass = u / 384, root = (u % 384) / 32;
                custom[i] = (bass > 0 ? (bass - 1 + up) % 12 + 1 : 0) * 384 + (root + up) % 12 * 32 + u % 32;
            }
            for (auto& m : mel[i]) if (const int n = m; n > 0) m = juce::jlimit(1, 127, n + shift);
        }
    }
    std::atomic<int> order[8] {{0}, {1}, {0}, {1}, {2}, {1}, {0}, {0}}, orderLen {6};
    std::atomic<bool> locked[24], playing {false};

    Processor() : AudioProcessor(BusesProperties().withOutput("Out", juce::AudioChannelSet::stereo(), true)) {
        const int start[3][4] = {{0,4,5,3}, {3,4,0,5}, {5,3,0,4}};
        for (int i = 0; i < 24; ++i) { degree[i] = start[i / 8][i % 4]; type[i] = 0; inv[i] = 0; locked[i] = false; custom[i] = -1; beats[i] = 0; }
        for (auto& n : len) n = 4;
        loadSamples();
    }

    // Weighted Markov chain over scale degrees, biased by mood
    void generate() {
        static const int next[7][7] = {
            {1,3,2,6,6,5,1}, {1,0,1,1,8,1,2}, {1,2,0,5,1,6,0}, {5,2,1,0,7,2,1},
            {8,1,1,3,0,5,0}, {2,5,2,7,4,0,0}, {8,1,4,1,1,2,0}};
        static const int bias[29][7] = {{3,1,1,3,3,3,0},{2,1,3,2,1,4,0},{2,4,3,1,3,2,1},{2,4,3,1,3,2,1},{2,4,3,1,3,2,1},{4,1,1,4,4,2,0},{2,1,1,3,3,4,0},{2,3,4,3,2,3,1},{3,1,2,1,2,4,0},{2,2,1,3,2,4,0},{3,4,2,1,4,2,1},{3,1,2,3,2,5,0},{3,3,1,3,2,2,0},{2,1,2,3,3,4,0},{2,4,3,1,3,2,1},{3,2,2,4,3,2,0},{3,3,2,3,3,3,0},{2,1,3,2,1,4,0},{3,3,3,4,3,3,1},{5,1,1,4,4,1,0},{4,1,1,4,4,2,0},{4,2,1,3,3,2,0},{3,1,2,2,2,4,1},{4,1,1,4,5,2,0},{2,3,3,4,3,3,0},{2,3,2,3,3,3,0},{3,1,1,2,3,4,0},{3,2,2,3,3,3,0},{4,2,2,4,3,2,0}};
        auto& rng = juce::Random::getSystemRandom();
        int prev = 0;
        for (int i = 0; i < len[cur]; ++i) {
            const int s = cur * 8 + i;
            if (! locked[s]) {
                int pick = 0;
                if (i > 0 || mood == 1) {
                    int w[7], total = 0;
                    for (int d = 0; d < 7; ++d) total += (w[d] = next[prev][d] * bias[mood][d]);
                    for (int r = rng.nextInt(total); r >= w[pick]; ++pick) r -= w[pick];
                }
                degree[s] = pick; custom[s] = -1;
            }
            prev = degree[s];
        }
    }

    Chord chord(int i) const {
        static const int scales[2][7] = {{0,2,4,5,7,9,11}, {0,2,3,5,7,8,10}};
        const int* sc = scales[minor.load()];
        const int deg = degree[i], k = key, ty = type[i];
        auto tone = [&](int step) { const int d = deg + step; return 48 + k + sc[d % 7] + 12 * (d / 7); };
        Chord c;
        c.root = (k + sc[deg]) % 12;
        c.size = 1;
        c.n[c.size++] = tone(0);
        c.n[c.size++] = ty == 2 ? tone(0) + 2 : ty == 3 ? tone(0) + 5 : tone(2);
        c.n[c.size++] = tone(4);
        if (ty == 4) c.n[c.size++] = tone(0) + 14;
        else if (ty == 1 || (ty == 0 && (sevenths || jazzy(mood)))) c.n[c.size++] = tone(6);
        if (const int u = custom[i]; u >= 0) {
            const auto& qu = qualities[u % 32];
            c.root = (u % 384) / 32;
            c.size = 1;
            for (int j = 0; j < qu.size; ++j) c.n[c.size++] = 48 + c.root + qu.iv[j];
        }
        for (int v = 0; v < inv[i]; ++v) {
            const int low = c.n[1] + 12;
            for (int j = 1; j < c.size - 1; ++j) c.n[j] = c.n[j + 1];
            c.n[c.size - 1] = low;
        }
        c.n[0] = c.n[1] - 12;
        if (const int u = custom[i]; u >= 384) c.n[0] = 36 + u / 384 - 1;
        return c;
    }

    juce::String name(int i) const {
        static const int scales[2][7] = {{0,2,4,5,7,9,11}, {0,2,3,5,7,8,10}};
        const int* sc = scales[minor.load()];
        const int deg = degree[i], ty = type[i];
        auto gap = [&](int step) { return (sc[(deg + step) % 7] - sc[deg] + 12) % 12; };
        const auto c = chord(i);
        juce::String s(noteNames[c.root]);
        if (const int u = custom[i]; u >= 0) {
            s << qualities[u % 32].name;
            if (c.n[0] % 12 != c.root) s << "/" << noteNames[c.n[0] % 12];
            return s;
        }
        const bool sev = ty == 1 || (ty == 0 && (sevenths || jazzy(mood)));
        if (ty == 2) s << "sus2";
        else if (ty == 3) s << "sus4";
        else if (gap(4) == 6) s << (sev ? "m7b5" : "dim");
        else {
            if (gap(2) == 3) s << "m";
            if (sev) s << (gap(6) == 11 ? "maj7" : "7");
            if (ty == 4) s << "add9";
        }
        if (c.n[0] % 12 != c.root) s << "/" << noteNames[c.n[0] % 12];
        return s;
    }

    // One bar of a part (0 chords, 1 bass, 2 melody), timed in quarter notes
    Bar bar(int i, int part, double offset, int pat = -1, int hatPat = -1) const {
        const auto c = chord(i);
        const double len = chordLen(i);
        Bar b;
        const float busy = cx[part];
        if (pat < 0 && part == 2 && melPat > 0 && melOn[i]) {
            for (int k = 0; k < 16 && k * 0.5 < len; ++k)
                if (const int m = mel[i][k]; m > 0) b.add(m, k * 0.5, k * 0.5 + 0.46);
            return b;
        }
        const int drumSet = part == 3 && pat >= 0 ? pat : drums.load(), hatSet = hatPat >= 0 ? hatPat : hat.load();
        const int bassSet = part == 1 && pat >= 0 ? pat : bassPat.load(), melSet = part == 2 && pat >= 0 ? pat : melPat.load();
        if (pat < 0 && hatPat < 0 && part == 3 && drums > 0 && drumOn[i]) {
            const int num[] = {36, 38, 42};
            for (int k = 0; k < 32 && k * 0.25 < len; ++k)
                for (int d = 0; d < 3; ++d)
                    if (hits[i][d].load() & (1u << k)) b.add(num[d], k * 0.25, k * 0.25 + 0.2);
            return b;
        }
        if (part == 3) {
            // main: Pop, Lo-fi, R&B, Rock, EDM, Trap, House, Bossa
            static const char* mains[28][2] = {{"x.......x.x.....","....x.......x..."},{"x......x..x.....","....x.......x..."},{"x.....x...x.....","....x.......x..x"},{"x.......x.x.....","....x.......x..."},{"x...x...x...x...","....x.......x..."},{"x......x.x....x.","........x......."},{"x...x...x...x...","....x.......x..."},{"x..xx..xx..xx..x","x..x..x...x..x.."},{"x......x..x.....","....x..x.x..x..."},{"x.......x.....x.","........x......."},{"x..x..x...x.....","....x..x.x..x..."},{"x.......x.......","....x.......x..."},{"x.........x..x..","....x.......x..."},{"x.......x.......","............x..."},{"x......xx.......","....x.......x..x"},{"x.........x.....","........x......."},{"x.........x.....","....x.....x....."},{"x.....x.x.......","....x.......x.x."},{"x.....x.x.....x.","....x.......x..."},{"x.......x.......","....x.......x.x."},{"........x.......","........x......."},{"xx..xx..xx..xx..","....x.......x..."},{"x.x.....x.x.....","....x.......x..."},{"x..x....x.x..x..","....x.......x..."},{"x...x...x...x...","....x.......x.x."},{"x...x...x...x...","...x..x....x..x."},{"x.....x...x.....","...x..x...x.x..."},{"x.......x.......","....x.......x..."}};
            // hats: eighths, quarters, offbeat, sixteenths, shuffle, rolls
            static const char* hats[6] = {"x.x.x.x.x.x.x.x.", "x...x...x...x...", "..x...x...x...x.",
                "xxxxxxxxxxxxxxxx", "x..xx..xx..xx..x", "x.x.x.x.x.xxx.xx"};
            // GhostKit pads: 36 kick, 37 rim, 38 snare, 42 closed hat, 46 open hat,
            // 49 crash, 51 ride, toms 50 47 45 41
            auto is = [drumSet](std::initializer_list<int> l) { for (int x : l) if (x == drumSet) return true; return false; };
            const bool openOff = is({5, 7, 11, 25}), rim = is({2, 8, 14, 16, 21, 28}), ride = is({17, 19}), ghost = is({3, 9, 11, 13, 18});
            const bool lastBar = i % 8 == this->len[i / 8] - 1;
            if (drumSet > 0)
                for (int k = 0; k * 0.25 < len; ++k) {
                    const int st = (k + (int) (offset * 4)) % 16;
                    const double t = k * 0.25;
                    if (lastBar && len >= 2 && busy >= 0.5f && t >= len - 1) {   // tom fill into the next section
                        const int toms[] = {50, 47, 45, 41};
                        const int n = juce::jlimit(0, 3, (int) ((t - (len - 1)) * 4));
                        b.add(toms[n], t, t + 0.22, 0.65f + 0.1f * (float) n);
                        if (n == 0) b.add(36, t, t + 0.22, 0.85f);
                        continue;
                    }
                    if (i % 8 == 0 && k == 0) b.add(49, t, t + 0.22, 0.85f);
                    if (mains[drumSet - 1][0][st] == 'x') b.add(36, t, t + 0.22, st == 0 ? 1.0f : 0.82f);
                    if (mains[drumSet - 1][1][st] == 'x') b.add(rim ? 37 : 38, t, t + 0.22, 0.9f);
                    else if (ghost && (st == 7 || st == 15)) b.add(38, t, t + 0.2, 0.25f);
                    const bool h = hats[hatSet - 1][st] == 'x';
                    if (busy < 0.25f ? (h && st % 4 == 0) : (h || (busy > 0.75f && st % 2 == 1))) {
                        const int cym = openOff && st % 4 == 2 ? 46 : ride ? 51 : 42;
                        b.add(cym, t, t + 0.2, st % 4 == 0 ? 0.72f : st % 2 == 0 ? 0.55f : 0.38f);
                    }
                }
        } else if (part == 0) {
            // 0 held, 1 strum, 2 arpeggio, 3 eighths, 4 quarters, 5 broken, 6 expressive
            const int pt = pat >= 0 ? pat : pattern.load(), tones = c.size - 1;
            const double gap = pt == 0 ? len : (pt == 2 || pt == 3 || pt == 5) ? 0.5 : pt == 6 ? len : 1.0;
            int k = 0;
            for (double t = 0; t < len; t += gap, ++k) {
                const double end = juce::jmin(len, t + gap) - 0.03;
                if (pt == 2) b.add(c.n[1 + k % tones], t, end);
                else for (int j = 1; j <= tones; ++j) {
                    if (pt == 5 && (j == 1) != (k % 2 == 0)) continue;
                    const double late = pt == 1 ? (j - 1) * 0.04 : pt == 6 ? (j - 1) * 0.5 : 0.0;
                    b.add(c.n[j], t + juce::jmin(late, len * 0.5), end);
                }
            }
            if (busy > 0.75f) b.add(c.n[1] + 12, juce::jmax(0.0, len - 0.5), len - 0.05);
        } else if (part == 1 && bassSet > 0) {
            const int low = c.n[0] - 12, fifth = 24 + c.root + 7;
            const double step = bassSet == 1 ? len : bassSet == 2 ? 2.0 : 0.5;
            int k = 0;
            for (double t = 0; t < len; t += step, ++k) {
                if (bassSet == 4 && (k % 8 == 1 || k % 8 == 2 || k % 8 == 5)) continue;   // syncopated
                const int note = bassSet == 2 && k % 2 ? fifth : bassSet == 5 && k % 2 ? low + 12 : low;
                b.add(note, t, juce::jmin(len, t + step) - 0.03);
            }
            if (busy > 0.75f && len >= 1) b.add(low + 12, len - 0.25, len - 0.05);
        } else if (part == 2 && melSet > 0) {
            static const int scales[2][7] = {{0,2,4,5,7,9,11}, {0,2,3,5,7,8,10}};
            juce::Random rng(seed * 7919 + i);
            const double step = (melSet == 1 ? 1.0 : melSet == 2 ? 0.5 : 2.0) * (busy > 0.75f ? 0.5 : busy < 0.25f ? 2.0 : 1.0);
            int prev = c.n[2] + 12;
            for (double t = 0; t < len; t += step) {
                int note = c.n[1 + rng.nextInt(c.size - 1)] + 12;
                if (std::fmod(t, 1.0) != 0) {   // off-beat: step along the scale
                    const int dir = rng.nextBool() ? 1 : -1;
                    note = prev + dir;
                    auto inScale = [&](int n) { for (int x : scales[minor.load()]) if ((n - key - x + 120) % 12 == 0) return true; return false; };
                    while (! inScale(note)) note += dir;
                }
                b.add(note, t, juce::jmin(len, t + step) - 0.04);
                prev = note;
            }
        }
        return b;
    }

    double chordLen(int slot) const { return beats[slot] > 0 ? (double) beats[slot] : barLen.load(); }
    // The slots in playing order: one section, or Verse Chorus Verse Chorus Bridge Chorus
    int sequence(int* out) const {
                int n = 0;
        for (int k = 0; k < (song ? orderLen.load() : 1); ++k) {
            const int sec = song ? order[k].load() : cur.load();
            for (int i = 0; i < len[sec]; ++i) out[n++] = sec * 8 + i;
        }
        return n;
    }
    double totalBeats() const {
        int q[64]; double t = 0;
        for (int i = 0, n = sequence(q); i < n; ++i) t += chordLen(q[i]);
        return t;
    }

    void checkpoint() {
        juce::MemoryBlock m;
        getStateInformation(m);
        undos.push_back(m);
        if (undos.size() > 50) undos.erase(undos.begin());
        redos.clear();
    }
    void step(std::vector<juce::MemoryBlock>& from, std::vector<juce::MemoryBlock>& to) {
        if (from.empty()) return;
        juce::MemoryBlock now;
        getStateInformation(now);
        to.push_back(now);
        setStateInformation(from.back().getData(), (int) from.back().getSize());
        from.pop_back();
    }

    void swapChords(int a, int b) {
        for (auto* arr : {degree, type, inv, custom, beats}) { const int t = arr[a]; arr[a] = arr[b].load(); arr[b] = t; }
        lyric[a].swapWith(lyric[b]);
        auto flip = [](auto& x, auto& y) { const auto t = x.load(); x = y.load(); y = t; };
        for (int k = 0; k < 16; ++k) flip(mel[a][k], mel[b][k]);
        for (int d = 0; d < 3; ++d) flip(hits[a][d], hits[b][d]);
        flip(melOn[a], melOn[b]); flip(drumOn[a], drumOn[b]);
        const bool l = locked[a]; locked[a] = locked[b].load(); locked[b] = l;
    }

    juce::File writeMidi(int part, int pat = -1, int hatPat = -1) const {
        juce::MidiMessageSequence seq;
        seq.addEvent(juce::MidiMessage::tempoMetaEvent(juce::roundToInt(60000000.0 / lastBpm)), 0);
        int q[64];
        double at = 0;
        for (int i = 0, n = sequence(q); i < n; at += chordLen(q[i]), ++i) {
            const auto b = bar(q[i], part, at, pat, hatPat);
            for (int j = 0; j < b.size; ++j) {
                seq.addEvent(juce::MidiMessage::noteOn(part == 3 ? 10 : part + 1, b.e[j].num, b.e[j].vel), (at + b.e[j].start) * 960);
                seq.addEvent(juce::MidiMessage::noteOff(part == 3 ? 10 : part + 1, b.e[j].num), (at + b.e[j].end) * 960);
            }
        }
        seq.updateMatchedPairs();
        juce::MidiFile mf;
        mf.setTicksPerQuarterNote(960);
        mf.addTrack(seq);
        const char* names[] = {"Chords", "Bass", "Melody", "Drums"};
        auto file = juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(juce::String("ChordGen-") + names[part] + ".mid");
        file.deleteFile();
        juce::FileOutputStream out(file);
        if (out.openedOk()) mf.writeTo(out);
        return file;
    }

    void prepareToPlay(double rate, int) override {
        sr = rate;
        reverb.setSampleRate(rate);
        reverb.setParameters({0.6f, 0.4f, 0.8f, 0.0f, 1.0f, 0.0f});
        reverb.reset();
    }
    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override {
        buffer.clear();
        midi.clear();
        double bpm = lastBpm, ppq = 0;
        bool host = false;
        if (auto* head = getPlayHead())
            if (auto p = head->getPosition()) {
                if (auto b = p->getBpm()) bpm = *b;
                if (auto sig = p->getTimeSignature()) barLen = sig->numerator * 4.0 / sig->denominator;
                if (auto q = p->getPpqPosition()) { ppq = *q; host = p->getIsPlaying(); }
            }
        // The DAW's tempo wins while it plays; otherwise use the typed BPM
        if (! host && userBpm > 0) bpm = userBpm;
        hostSync = host;
        lastBpm = bpm;
        // Follow the DAW while it plays; otherwise the Play button previews
        const bool run = host || playing;
        if (rewind.exchange(false) || host || ! playing) pos = 0;
        const double start = host ? ppq : pos, inc = bpm / (60.0 * sr);
        int order[64];
        const int count = sequence(order);
        const double total = totalBeats();
        int playingSlot = -1;

        if (const int a = audition.exchange(0); a > 0) { voice[3][a].ring = true; voice[3][a].age = 0; }

        Bar b[4];
        double current = -1.0e18;
        for (int i = 0; i < buffer.getNumSamples(); ++i) {
            const double q = start + i * inc, cycle = std::floor(q / total);
            double t = q - cycle * total, at = 0;
            int k = 0;
            while (k < count - 1 && t >= chordLen(order[k])) { at += chordLen(order[k]); t -= chordLen(order[k]); ++k; }
            if (run && cycle * 64 + k != current) {
                for (int part = 0; part < 4; ++part) b[part] = bar(order[k], part, at);
                current = cycle * 64 + k;
            }
            if (run) { playingSlot = order[k]; progress = (float) (t / chordLen(order[k])); }
            float x = 0, send = 0;
            for (int part = 0; part < 4; ++part) {
                const int snd = part == 0 ? sound.load() : part == 1 ? bassSound.load() : melSound.load();
                const float attack = (float) (1.0 / (sr * (part < 3 && snd == 2 ? 0.25 : 0.003)));
                const float release = (float) (1.0 / (sr * (snd == 2 ? 0.3 : 0.012)));
                const int channel = part == 3 ? 10 : part + 1;
                float px = 0;
                bool want[128] {};
                float vel[128] {};
                if (run)
                    for (int j = 0; j < b[part].size; ++j)
                        if (t >= b[part].e[j].start && t < b[part].e[j].end) { want[b[part].e[j].num] = true; vel[b[part].e[j].num] = b[part].e[j].vel; }
                for (int n = 0; n < 128; ++n) {
                    auto& v = voice[part][n];
                    if (want[n] != v.on) {
                        v.on = want[n];
                        if (v.on) { v.age = 0; if (part == 3) { v.ring = true; v.vel = vel[n]; } }
                        if (part == 3 || ! drumsOnly)
                            midi.addEvent(v.on ? juce::MidiMessage::noteOn(channel, n, part == 3 ? v.vel : 0.8f) : juce::MidiMessage::noteOff(channel, n), i);
                    }
                    if (part == 3) {   // drums are one-shots: let each hit ring out
                        if (! v.ring) continue;
                        bool done = false;
                        px += vol[part] * (v.vel / 0.8f) * hit(n, v.age, done);
                        v.ring = ! done;
                        v.age += 1.0 / sr;
                        continue;
                    }
                    v.env = juce::jlimit(0.0f, 1.0f, v.env + (v.on ? attack : -release));
                    if (v.env <= 0) continue;
                    px += v.env * vol[part] * tone(snd, v.phase, v.age);
                    v.phase += juce::MathConstants<double>::twoPi * juce::MidiMessage::getMidiNoteInHertz(n) / sr;
                    v.age += 1.0 / sr;
                }
                const float d = drive[part], t = toneAmt[part];
                if (d > 0) px = std::tanh(px * (1 + 4 * d)) / (1 + d);
                low[part] += (0.03f + 0.97f * t * t) * (px - low[part]);
                x += low[part];
                send += low[part] * space[part];
            }
            reverb.processMono(&send, 1);
            x += send;
            for (int ch = 0; ch < buffer.getNumChannels(); ++ch) buffer.setSample(ch, i, std::tanh(x * 0.1f));
            if (run && click) {   // metronome: a short beep on each beat, higher on beat one
                const double since = (q - std::floor(q)) * 60.0 / bpm;
                if (since < 0.03) {
                    const double f = std::fmod(std::floor(q), barLen.load()) < 0.5 ? 1760.0 : 1175.0;
                    const float tick = (float) (0.3 * std::sin(juce::MathConstants<double>::twoPi * f * since) * std::exp(-150 * since));
                    for (int ch = 0; ch < buffer.getNumChannels(); ++ch) buffer.addSample(ch, i, tick);
                }
            }
        }
        nowBar = playingSlot;
        if (! host && playing) pos += buffer.getNumSamples() * inc;
    }

    static float tone(int snd, double p, double a) {
        using std::sin; using std::exp;
        if (snd == 1) return (float) (sin(p + 1.5 * exp(-3 * a) * sin(p)) * exp(-1.2 * a));         // e-piano (FM)
        if (snd == 2) return (float) (0.5 * (sin(p) + sin(p * 1.004) + 0.4 * sin(2 * p) + 0.2 * sin(3 * p))); // pad
        if (snd == 3) return (float) ((sin(p) + 0.5 * exp(-4 * a) * sin(2 * p) + 0.3 * exp(-6 * a) * sin(3 * p)) * exp(-3 * a)); // pluck
        if (snd == 4) return (float) (sin(p) * exp(-2 * a) + 0.6 * sin(2 * p) * exp(-3 * a) + 0.4 * sin(3 * p) * exp(-5 * a) + 0.25 * sin(4 * p) * exp(-7 * a)); // guitar
        if (snd == 5) return (float) (0.7 * std::tanh(3 * sin(p)) + 0.3 * sin(2 * p));   // synth bass
        if (snd == 6) return (float) ((sin(p) + 0.5 * sin(2.001 * p) * exp(-2 * a) + 0.25 * sin(3.003 * p) * exp(-4 * a)) * exp(-1.5 * a)); // piano
        if (snd == 7) return (float) ((sin(p) + 0.6 * sin(2.76 * p) * exp(-3 * a) + 0.3 * sin(5.4 * p) * exp(-6 * a)) * exp(-2 * a)); // bell
        if (snd == 8) return (float) (0.55 * (sin(p) + sin(2 * p) / 2 + sin(3 * p) / 3 + sin(4 * p) / 4 + sin(5 * p) / 5)); // synthwave
        if (snd == 9) return (float) std::tanh(1.5 * (sin(p) + sin(1.012 * p)));   // reese
        return (float) sin(p);
    }

    float drum(int note, double a) {
        const double tau = juce::MathConstants<double>::twoPi;
        const double hiss = noise.nextDouble() * 2 - 1;
        if (note == 36) return (float) (2.0 * std::sin(tau * (45 * a + 3.3 * (1 - std::exp(-30 * a)))) * std::exp(-8 * a));
        if (note == 38) return (float) (hiss * std::exp(-18 * a) + 0.5 * std::sin(tau * 180 * a) * std::exp(-20 * a));
        if (note == 41 || note == 45 || note == 47 || note == 50) {
            const double f = note == 41 ? 80 : note == 45 ? 110 : note == 47 ? 145 : 190;
            return (float) (1.4 * std::sin(tau * (f * a + 2.0 * (1 - std::exp(-20 * a)))) * std::exp(-9 * a));
        }
        if (note == 46) return (float) (0.4 * hiss * std::exp(-12 * a));
        if (note == 49) return (float) (0.45 * hiss * std::exp(-3.5 * a));
        if (note == 51) return (float) (0.12 * hiss * std::exp(-9 * a) + 0.25 * std::sin(tau * 3150 * a) * std::exp(-7 * a));
        return (float) (0.5 * hiss * std::exp(-60 * a));
    }

    void getStateInformation(juce::MemoryBlock& data) override {
        juce::MemoryOutputStream o(data, false);
        o.writeInt(0x43473034);
        for (auto* v : {&key, &minor, &mood, &len[0], &len[1], &len[2], &sevenths, &pattern, &sound, &bassPat, &melPat, &seed, &cur, &song, &drums, &bassSound, &melSound}) o.writeInt(v->load());
        for (auto& v : vol) o.writeFloat(v);
        for (int i = 0; i < 24; ++i) { o.writeInt(degree[i]); o.writeInt(type[i]); o.writeInt(inv[i]); o.writeBool(locked[i]); o.writeInt(custom[i]); o.writeInt(beats[i]); }
        o.writeInt(hat);
        for (auto* a : {cx, space, toneAmt, drive}) for (int i = 0; i < 4; ++i) o.writeFloat(a[i]);
        for (auto& t : lyric) o.writeString(t);
        o.writeInt(orderLen);
        for (auto& v : order) o.writeInt(v);
        for (int i = 0; i < 24; ++i) {
            o.writeInt(melOn[i]); o.writeInt(drumOn[i]);
            for (auto& m : mel[i]) o.writeInt(m);
            for (auto& h : hits[i]) o.writeInt((int) h.load());
        }
        for (auto& v : piece) o.writeInt(v);
        o.writeDouble(userBpm);
        o.writeBool(drumsOnly);
    }
    void setStateInformation(const void* data, int size) override {
        juce::MemoryInputStream in(data, (size_t) size, false);
        if (size < 592 || in.readInt() != 0x43473034) return;
        for (auto& t : lyric) t.clear();
        for (int i = 0; i < 24; ++i) clearEdits(i);
        for (auto* v : {&key, &minor, &mood, &len[0], &len[1], &len[2], &sevenths, &pattern, &sound, &bassPat, &melPat, &seed, &cur, &song, &drums, &bassSound, &melSound}) *v = in.readInt();
        for (auto& v : vol) v = in.readFloat();
        for (int i = 0; i < 24; ++i) { degree[i] = in.readInt(); type[i] = in.readInt(); inv[i] = in.readInt(); locked[i] = in.readBool(); custom[i] = in.readInt(); beats[i] = in.readInt(); }
        if (in.isExhausted()) return;
        hat = juce::jlimit(1, 6, in.readInt());
        for (auto* a : {cx, space, toneAmt, drive}) for (int i = 0; i < 4; ++i) a[i] = in.readFloat();
        for (auto& t : lyric) t = in.readString();
        if (in.isExhausted()) return;
        orderLen = juce::jlimit(1, 8, in.readInt());
        for (auto& v : order) v = juce::jlimit(0, 2, in.readInt());
        if (in.isExhausted()) return;
        for (int i = 0; i < 24; ++i) {
            melOn[i] = in.readInt(); drumOn[i] = in.readInt();
            for (auto& m : mel[i]) m = juce::jlimit(0, 127, in.readInt());
            for (auto& h : hits[i]) h = (juce::uint32) in.readInt();
        }
        if (in.isExhausted()) return;
        for (int i = 0; i < 3; ++i) in.readInt();   // kit choice from v8/v9, no longer used
        if (in.isExhausted()) return;
        userBpm = in.readDouble();
        if (userBpm > 0) lastBpm = userBpm.load();
        if (in.isExhausted()) return;
        drumsOnly = in.readBool();
    }

    // Offline render of the built-in sounds, using a copy of the current state
    void writeWav(const juce::File& file) {
        Processor r;
        juce::MemoryBlock m;
        getStateInformation(m);
        r.setStateInformation(m.getData(), (int) m.getSize());
        r.barLen = barLen.load(); r.lastBpm = lastBpm.load(); r.userBpm = lastBpm.load(); r.playing = true;
        r.prepareToPlay(44100, 512);
        std::unique_ptr<juce::OutputStream> out = file.createOutputStream();
        if (out == nullptr) return;
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::AudioFormatWriter> w(wav.createWriterFor(out.get(), 44100, 2, 16, {}, 0));
        if (w == nullptr) return;
        out.release();
        juce::AudioBuffer<float> buf(2, 512);
        juce::MidiBuffer midi;
        for (auto left = (juce::int64) (r.totalBeats() * 60.0 / r.lastBpm * 44100); left > 0; left -= 512) {
            r.processBlock(buf, midi);
            w->writeFromAudioSampleBuffer(buf, 0, (int) juce::jmin(left, (juce::int64) 512));
        }
    }

    // One-page chord sheet written as a minimal PDF
    void writePdf(const juce::File& file) const {
        juce::String text = "BT /F1 20 Tf 50 780 Td (ChordGen chord sheet) Tj /F1 14 Tf\n";
        const char* names[] = {"Verse", "Chorus", "Bridge"};
        for (int sec = 0; sec < 3; ++sec) {
            text << "0 -30 Td (" << names[sec] << ") Tj\n";
            for (int i = 0; i < len[sec]; ++i) {
                const int n = sec * 8 + i;
                juce::String words;
                for (auto ch : lyric[n]) if (ch >= 32 && ch < 127) words << juce::String::charToString(ch);
                words = words.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)");
                text << "0 -20 Td (" << name(n) << " [" << (int) chordLen(n) << "]   " << words << ") Tj\n";
            }
        }
        text << "0 -50 Td (Numbers in brackets are beats.) Tj ET";
        const juce::String objects[] = {"<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>",
            "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
            "<</Length " + juce::String(text.length()) + ">>stream\n" + text + "\nendstream"};
        juce::String pdf = "%PDF-1.4\n", xref = "xref\n0 6\n0000000000 65535 f \n";
        for (int i = 0; i < 5; ++i) {
            xref << juce::String(pdf.length()).paddedLeft('0', 10) << " 00000 n \n";
            pdf << (i + 1) << " 0 obj" << objects[i] << "endobj\n";
        }
        const int start = pdf.length();
        pdf << xref << "trailer<</Size 6/Root 1 0 R>>\nstartxref\n" << start << "\n%%EOF";
        file.replaceWithData(pdf.toRawUTF8(), pdf.getNumBytesAsUTF8());
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "ChordGen"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return true; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
private:
    double sr = 44100, pos = 0;
    struct Voice { double phase = 0, age = 0; float env = 0; bool on = false, ring = false; float vel = 0.8f; } voice[4][128];
    juce::Random noise;
    juce::Reverb reverb;
    float low[4] {};
};

struct DragPad : juce::Label {
    Processor& p;
    int part;
    std::function<void()> click;
    DragPad(Processor& proc, int partIndex, const char* text) : p(proc), part(partIndex) {
        setText(text, juce::dontSendNotification);
    }
    void paint(juce::Graphics& g) override {
        const juce::uint32 colours[] = {0xff2dd4bf, 0xfffbbf24, 0xfffb7185, 0xff818cf8};
        auto r = getLocalBounds().reduced(3);
        g.setColour(juce::Colour(0xff242c34));
        g.fillRoundedRectangle(r.toFloat(), 12.0f);
        r.reduce(12, 10);
        g.setColour(juce::Colour(colours[part]));
        g.fillRoundedRectangle(r.removeFromTop(6).removeFromLeft(32).toFloat(), 3.0f);
        g.setColour(juce::Colours::white);
        g.setFont(17.0f);
        g.drawText(getText(), r.removeFromTop(28), juce::Justification::bottomLeft);
        g.setColour(juce::Colours::grey);
        g.setFont(12.0f);
        g.drawText("Edit / drag MIDI", r, juce::Justification::centredLeft);
    }
    void mouseUp(const juce::MouseEvent& e) override { if (! e.mouseWasDraggedSinceMouseDown() && click) click(); }
    void mouseDrag(const juce::MouseEvent&) override {
        if (! juce::DragAndDropContainer::findParentDragContainerFor(this)->isDragAndDropActive())
            juce::DragAndDropContainer::performExternalDragDropOfFiles({ p.writeMidi(part).getFullPathName() }, false, this);
    }
};

struct Piano : juce::Component {
    Chord c;
    void paint(juce::Graphics& g) override {
        const float w = getWidth() / 21.0f, h = (float) getHeight();
        auto lit = [this](int n) { for (int j = 1; j < c.size; ++j) if (c.n[j] == n) return true; return false; };
        const int white[] = {0,2,4,5,7,9,11};
        for (int i = 0; i < 21; ++i) {
            g.setColour(lit(48 + 12 * (i / 7) + white[i % 7]) ? juce::Colour(0xff2dd4bf) : juce::Colours::white);
            g.fillRect(i * w, 0.0f, w - 1, h);
        }
        for (int i = 0; i < 21; ++i)
            if (i % 7 != 2 && i % 7 != 6) {
                g.setColour(lit(49 + 12 * (i / 7) + white[i % 7]) ? juce::Colour(0xff0f766e) : juce::Colours::black);
                g.fillRect((i + 0.65f) * w, 0.0f, w * 0.7f, h * 0.6f);
            }
    }
};

struct Guitar : juce::Component {
    Chord c;
    void paint(juce::Graphics& g) override {
        const int open[] = {40,45,50,55,59,64};
        const float dx = (getWidth() - 16) / 5.0f, dy = (getHeight() - 14) / 4.0f;
        g.setColour(juce::Colours::grey);
        for (int i = 0; i < 6; ++i) g.drawLine(8 + i * dx, 12, 8 + i * dx, 12 + 4 * dy);
        for (int f = 0; f < 5; ++f) g.drawLine(8, 12 + f * dy, 8 + 5 * dx, 12 + f * dy);
        bool started = false;
        for (int s = 0; s < 6; ++s) {
            int fret = -1;
            for (int f = 0; f <= 4 && fret < 0; ++f)
                for (int j = started ? 1 : 0; j < (started ? c.size : 1); ++j)
                    if ((open[s] + f - c.n[j]) % 12 == 0) { fret = f; break; }
            started = started || fret >= 0;
            g.setColour(juce::Colour(0xff2dd4bf));
            const float x = 8 + s * dx;
            if (fret > 0) g.fillEllipse(x - 4, 12 + (fret - 0.5f) * dy - 4, 8, 8);
            else g.drawText(fret == 0 ? "o" : "x", (int) x - 6, 0, 12, 12, juce::Justification::centred);
        }
    }
};

static juce::File keyFile() { return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory).getChildFile("ChordGen.key"); }

// Blocking network call: run it off the message thread
static juce::String askClaude(const juce::String& apiKey, const juce::String& vibe) {
    auto* msg = new juce::DynamicObject();
    msg->setProperty("role", "user");
    msg->setProperty("content", "Write a chord progression of 4 to 8 chords for: " + vibe + ". Reply with only the chord names separated by spaces. Use # or b, and only these suffixes: m 7 maj7 m7 dim m7b5 dim7 aug sus2 sus4 add9 6 m6 9. No slash chords.");
    auto* body = new juce::DynamicObject();
    body->setProperty("model", "claude-haiku-5-5");
    body->setProperty("max_tokens", 300);
    body->setProperty("messages", juce::Array<juce::var> { juce::var(msg) });
    auto stream = juce::URL("https://api.anthropic.com/v1/messages").withPOSTData(juce::JSON::toString(juce::var(body)))
        .createInputStream(juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
            .withExtraHeaders("x-api-key: " + apiKey + "\r\nanthropic-version: 2023-06-01\r\ncontent-type: application/json")
            .withConnectionTimeoutMs(20000));
    if (stream == nullptr) return {};
    const auto reply = juce::JSON::parse(stream->readEntireStreamAsString());
    juce::String text;
    if (auto* parts = reply["content"].getArray())
        for (auto& part : *parts) if (part["type"].toString() == "text") text << part["text"].toString();
    return text;
}

struct XY : juce::Component {
    float x = 0.5f, y = 0.8f;
    std::function<void()> change;
    void paint(juce::Graphics& g) override {
        g.setColour(juce::Colour(0xff1a2026));
        g.fillRoundedRectangle(getLocalBounds().toFloat(), 12.0f);
        g.setColour(juce::Colours::grey);
        g.drawText("LOUD", getLocalBounds().reduced(8), juce::Justification::centredTop);
        g.drawText("SIMPLE", getLocalBounds().reduced(8), juce::Justification::bottomLeft);
        g.drawText("BUSY", getLocalBounds().reduced(8), juce::Justification::bottomRight);
        g.setColour(juce::Colour(0xff2dd4bf));
        g.fillEllipse(x * (getWidth() - 24), (1 - y) * (getHeight() - 24), 24, 24);
    }
    void mouseDown(const juce::MouseEvent& e) override { mouseDrag(e); }
    void mouseDrag(const juce::MouseEvent& e) override {
        x = juce::jlimit(0.0f, 1.0f, (float) e.x / getWidth());
        y = juce::jlimit(0.0f, 1.0f, 1.0f - (float) e.y / getHeight());
        repaint();
        if (change) change();
    }
};

struct PatternView : juce::Component {
    Bar b;
    double len = 4;
    void paint(juce::Graphics& g) override {
        int lo = 127, hi = 0;
        for (int i = 0; i < b.size; ++i) { lo = juce::jmin(lo, b.e[i].num); hi = juce::jmax(hi, b.e[i].num); }
        g.setColour(juce::Colour(0xff2dd4bf));
        for (int i = 0; i < b.size; ++i) {
            const float x = (float) (b.e[i].start / len) * getWidth();
            const float w = (float) ((b.e[i].end - b.e[i].start) / len) * getWidth();
            const float y = (getHeight() - 6) * (1.0f - (b.e[i].num - lo) / (float) juce::jmax(1, hi - lo));
            g.fillRoundedRectangle(x, y, juce::jmax(5.0f, w - 2), 5.0f, 2.5f);
        }
    }
};

// Piano roll (drums == false) or drum grid for one chord
struct NoteGrid : juce::Component {
    Processor& p;
    int slot = 0;
    bool drums = false;
    juce::TextButton reset {"Reset"}, close {"Close"};
    NoteGrid(Processor& pr) : p(pr) {
        addAndMakeVisible(reset); addAndMakeVisible(close);
        reset.onClick = [this] { p.checkpoint(); (drums ? p.drumOn[slot] : p.melOn[slot]) = 0; repaint(); };
        close.onClick = [this] { setVisible(false); };
    }
    int rows() const { return drums ? 3 : 36; }
    int steps() const { return juce::jmin(drums ? 32 : 16, (int) (p.chordLen(slot) * (drums ? 4 : 2))); }
    juce::Rectangle<float> area() const { return getLocalBounds().toFloat().withTrimmedTop(36).withTrimmedLeft(60).reduced(4); }
    void resized() override {
        close.setBounds(getWidth() - 90, 4, 80, 28);
        reset.setBounds(getWidth() - 180, 4, 80, 28);
    }
    bool isOn(int row, int k) const {
        const auto b = p.bar(slot, drums ? 3 : 2, 0);
        const int num[] = {42, 38, 36};
        const int want = drums ? num[row] : 90 - row;
        const double step = drums ? 0.25 : 0.5;
        for (int j = 0; j < b.size; ++j)
            if (b.e[j].num == want && (int) (b.e[j].start / step) == k) return true;
        return false;
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff1b1b1f));
        g.setColour(juce::Colours::white);
        g.drawText((drums ? "Drum grid: " : "Piano roll: ") + p.name(slot), 8, 4, 300, 28, juce::Justification::centredLeft);
        const auto a = area();
        const float w = a.getWidth() / steps(), h = a.getHeight() / rows();
        const char* names[] = {"Hat", "Snare", "Kick"};
        g.setFont(10.0f);
        for (int row = 0; row < rows(); ++row) {
            const float y = a.getY() + row * h;
            g.setColour(juce::Colours::grey);
            g.drawText(drums ? juce::String(names[row]) : juce::MidiMessage::getMidiNoteName(90 - row, true, true, 4),
                       juce::Rectangle<float>(4, y, 52, h), juce::Justification::centredRight);
            for (int k = 0; k < steps(); ++k) {
                g.setColour(isOn(row, k) ? juce::Colour(0xff2dd4bf) : juce::Colour(k % (drums ? 4 : 2) ? 0xff2a2a30 : 0xff34343b));
                g.fillRect(a.getX() + k * w + 1, y + 0.5f, w - 2, h - 1);
            }
        }
    }
    // copy the generated bar into editable cells before the first change
    void take() {
        auto& on = drums ? p.drumOn[slot] : p.melOn[slot];
        if (drums && p.drums == 0) p.drums = 1;
        if (! drums && p.melPat == 0) p.melPat = 1;
        if (on) return;
        const auto b = p.bar(slot, drums ? 3 : 2, 0);
        if (drums) for (auto& x : p.hits[slot]) x = 0;
        else for (auto& x : p.mel[slot]) x = 0;
        for (int j = 0; j < b.size; ++j) {
            const int k = (int) (b.e[j].start / (drums ? 0.25 : 0.5)), n = b.e[j].num;
            if (drums && k < 32) { auto& h = p.hits[slot][n == 36 ? 0 : n == 38 ? 1 : 2]; h = h.load() | (1u << k); }
            if (! drums && k < 16) p.mel[slot][k] = n;
        }
        on = 1;
    }
    void mouseDown(const juce::MouseEvent& e) override {
        const auto a = area();
        if (! a.contains(e.position)) return;
        const int k = juce::jmin(steps() - 1, (int) ((e.position.x - a.getX()) / a.getWidth() * steps()));
        const int row = juce::jmin(rows() - 1, (int) ((e.position.y - a.getY()) / a.getHeight() * rows()));
        p.checkpoint();
        take();
        if (drums) { auto& h = p.hits[slot][2 - row]; h = h.load() ^ (1u << k); }
        else p.mel[slot][k] = p.mel[slot][k] == 90 - row ? 0 : 90 - row;
        repaint();
    }
};

struct Template { const char* name; int minor, length, sevenths, deg[8]; };
static const Template templates[] = {
    {"Pop anthem", 0, 4, 0, {0,4,5,3}}, {"50s doo-wop", 0, 4, 0, {0,5,3,4}}, {"Jazz ii-V-I", 0, 4, 1, {1,4,0,0}},
    {"Cinematic minor", 1, 4, 0, {0,5,2,6}}, {"Descending minor", 1, 4, 0, {0,6,5,4}}, {"Canon", 0, 8, 0, {0,4,5,2,3,0,3,4}}, {"Retro funk", 1, 4, 1, {0,3,6,2}}, {"80s synth-pop", 0, 4, 0, {3,0,4,5}},
    {"Silky R&B soul", 0, 4, 1, {3,2,1,0}}, {"Acoustic love", 0, 4, 0, {0,2,3,4}}, {"Old-school OPM ballad", 0, 4, 0, {0,5,1,4}}, {"Heartfelt acoustic", 0, 4, 0, {0,2,5,3}}};

static juce::File favoritesFolder() {
    auto f = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory).getChildFile("ChordGenFavorites");
    f.createDirectory();
    return f;
}

static const juce::Colour ink {0xff0c1514}, panel {0xff14211f}, card {0xff213330}, teal {0xff2dd4bf}, amber {0xfffbbf24}, coral {0xfffb7185};

struct Look : juce::LookAndFeel_V4 {
    juce::Typeface::Ptr face = juce::Typeface::createSystemTypefaceFor(BinaryData::Coolvetica_Rg_otf, BinaryData::Coolvetica_Rg_otfSize);
    juce::Typeface::Ptr getTypefaceForFont(const juce::Font&) override { return face; }
    ~Look() override { juce::LookAndFeel::setDefaultLookAndFeel(nullptr); }
    Look() {
        juce::LookAndFeel::setDefaultLookAndFeel(this);
        juce::Typeface::clearTypefaceCache();
        setColour(juce::ComboBox::backgroundColourId, card);
        setColour(juce::ComboBox::outlineColourId, juce::Colours::transparentBlack);
        setColour(juce::PopupMenu::backgroundColourId, panel);
        setColour(juce::TextButton::buttonColourId, card);
        setColour(juce::Slider::trackColourId, teal.withAlpha(0.45f));
    }
    void drawButtonBackground(juce::Graphics& g, juce::Button& b, const juce::Colour& c, bool over, bool) override {
        g.setColour(over ? c.brighter(0.15f) : c);
        g.fillRoundedRectangle(b.getLocalBounds().toFloat().reduced(1), 10.0f);
    }
};

struct ChordCard : juce::TextButton {
    float glow = 0, pop = 0, progress = 0;
    void paintButton(juce::Graphics& g, bool over, bool) override {
        auto r = getLocalBounds().toFloat().reduced(1);
        const float shrink = juce::jlimit(0.0f, 1.0f, pop);   // bounce-in after new chords
        g.addTransform(juce::AffineTransform::scale(1 - 0.3f * shrink, 1 - 0.3f * shrink, r.getCentreX(), r.getCentreY()));
        const bool now = glow > 0.5f;
        g.setColour((over ? card.brighter(0.15f) : card).interpolatedWith(teal, glow));
        g.fillRoundedRectangle(r, 12.0f);
        if (getToggleState()) { g.setColour(teal); g.drawRoundedRectangle(r.reduced(1), 11.0f, 2.0f); }
        const auto n = getButtonText();
        const int cut = (n[1] == '#' || n[1] == 'b') ? 2 : 1;
        auto area = getLocalBounds().reduced(4);
        g.setColour(now ? ink : juce::Colours::white);
        g.setFont(30.0f);
        g.drawText(n.substring(0, cut), area.removeFromTop(area.getHeight() * 3 / 5), juce::Justification::centredBottom);
        g.setFont(15.0f);
        g.drawFittedText(n.substring(cut), area.removeFromTop(22), juce::Justification::centred, 1);
        if (progress > 0) { g.setColour(ink.withAlpha(0.6f)); g.fillRoundedRectangle(r.getX() + 8, r.getBottom() - 9, (r.getWidth() - 16) * progress, 4, 2); }
        if (getProperties()["locked"]) { g.setColour(amber); g.fillEllipse(r.getRight() - 16, r.getY() + 8, 8, 8); }
    }
};

struct PlayButton : juce::TextButton {
    float wave = 0;
    void paintButton(juce::Graphics& g, bool, bool) override {
        auto r = getLocalBounds().toFloat();
        r = r.withSizeKeepingCentre(r.getHeight(), r.getHeight()).reduced(8);
        if (getToggleState()) { g.setColour(teal.withAlpha(1 - wave)); g.drawEllipse(r.expanded(7 * wave), 3.0f); }
        g.setColour(juce::Colours::white);
        g.fillEllipse(r);
        g.setColour(ink);
        const float x = r.getCentreX(), y = r.getCentreY();
        if (getToggleState()) { g.fillRect(x - 10, y - 11, 7.0f, 22.0f); g.fillRect(x + 3, y - 11, 7.0f, 22.0f); }
        else { juce::Path t; t.addTriangle(x - 7, y - 12, x - 7, y + 12, x + 13, y); g.fillPath(t); }
    }
};

struct Strip : juce::Component {
    Processor& p;
    int part = 0, slot = 0, chosen = 0;
    bool hats = false;
    int cols = 0;   // 0 = everything on one row
    int perRow() const { return cols > 0 ? cols : juce::jmax(1, names.size()); }
    int rowCount() const { return juce::jmax(1, (names.size() + perRow() - 1) / perRow()); }
    juce::StringArray names;
    std::function<void(int)> pick;
    Strip(Processor& pr) : p(pr) {}
    int first() const { return part == 0 ? 0 : 1; }
    void paint(juce::Graphics& g) override {
        const float w = getWidth() / (float) perRow(), h = getHeight() / (float) rowCount();
        for (int n = 0; n < names.size(); ++n) {
            const int value = n + first();
            juce::Rectangle<float> cell((n % perRow()) * w + 2, (n / perRow()) * h, w - 4, h - (rowCount() > 1 ? 4 : 0));
            g.setColour(value == chosen ? teal.withAlpha(0.35f) : card);
            g.fillRoundedRectangle(cell, 8.0f);
            g.setColour(juce::Colours::white);
            g.setFont(11.0f);
            g.drawFittedText(names[n], cell.removeFromBottom(16).toNearestInt(), juce::Justification::centred, 1);
            const auto b = hats ? p.bar(slot, 3, 0, -1, value) : p.bar(slot, part, 0, value);
            int lo = 127, hi = 0;
            for (int k = 0; k < b.size; ++k) { lo = juce::jmin(lo, b.e[k].num); hi = juce::jmax(hi, b.e[k].num); }
            cell = cell.reduced(4);
            const float unit = cell.getWidth() / (float) p.chordLen(slot);
            g.setColour(teal);
            for (int k = 0; k < b.size; ++k)
                if (! hats || b.e[k].num == 42 || b.e[k].num == 46 || b.e[k].num == 51)
                    g.fillRect(cell.getX() + (float) b.e[k].start * unit, cell.getBottom() - 3 - (cell.getHeight() - 3) * (b.e[k].num - lo) / (float) juce::jmax(1, hi - lo),
                               juce::jmax(1.5f, (float) (b.e[k].end - b.e[k].start) * unit * 0.8f), 2.0f);
        }
    }
    // Tap picks a pattern. Drag drops it into the DAW as MIDI.
    int cellAt(juce::Point<int> at) const {
        if (! getLocalBounds().contains(at)) return -1;
        return at.y * rowCount() / getHeight() * perRow() + at.x * perRow() / getWidth();
    }
    void mouseUp(const juce::MouseEvent& e) override {
        const int n = cellAt(e.getMouseDownPosition());
        if (! e.mouseWasDraggedSinceMouseDown() && pick && n >= 0 && n < names.size()) pick(n + first());
    }
    void mouseDrag(const juce::MouseEvent& e) override {
        const int n = cellAt(e.getMouseDownPosition());
        auto* drag = juce::DragAndDropContainer::findParentDragContainerFor(this);
        if (! e.mouseWasDraggedSinceMouseDown() || n < 0 || n >= names.size() || drag == nullptr || drag->isDragAndDropActive()) return;
        const auto file = hats ? p.writeMidi(3, -1, n + first()) : p.writeMidi(part, n + first());
        juce::DragAndDropContainer::performExternalDragDropOfFiles({ file.getFullPathName() }, false, this);
    }
};

// Tempo pop-up: tap, - and +, slider and metronome. Every part follows this tempo.
struct TempoPanel : juce::Component {
    Processor& p;
    juce::TextButton tap {"Tap tempo"}, minus {"-"}, plus {"+"}, metro {"Metronome"}, done {"Done"};
    juce::Label value;
    juce::Slider slider;
    juce::uint32 taps[5] {};
    int count = 0;
    TempoPanel(Processor& pr) : p(pr) {
        for (juce::Component* c : std::initializer_list<juce::Component*>{&tap, &minus, &plus, &metro, &done, &value, &slider}) addAndMakeVisible(c);
        value.setJustificationType(juce::Justification::centred);
        value.setFont(juce::Font(48.0f));
        value.setEditable(true);   // click the number to type one
        value.onTextChange = [this] { set(value.getText().getIntValue()); };
        slider.setSliderStyle(juce::Slider::LinearHorizontal);
        slider.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
        slider.setRange(40, 300, 1);
        slider.onValueChange = [this] { set((int) slider.getValue()); };
        minus.onClick = [this] { set(bpm() - 1); };
        plus.onClick = [this] { set(bpm() + 1); };
        tap.onClick = [this] { tapped(); };
        metro.setClickingTogglesState(true);
        metro.setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff0f766e));
        metro.onClick = [this] { p.click = metro.getToggleState(); };
        done.onClick = [this] { setVisible(false); };
    }
    int bpm() const { return juce::roundToInt(p.lastBpm.load()); }
    void set(int v) {
        if (v > 0 && ! p.hostSync) p.userBpm = p.lastBpm = (double) juce::jlimit(40, 300, v);
        refresh();
    }
    void tapped() {   // average of the last few taps
        const auto now = juce::Time::getMillisecondCounter();
        if (count > 0 && now - taps[(count - 1) % 5] > 2000) count = 0;
        taps[count % 5] = now;
        ++count;
        const int n = juce::jmin(count, 5);
        if (n > 1) set(juce::roundToInt(60000.0 * (n - 1) / juce::jmax(1.0, (double) (now - taps[(count - n) % 5]))));
    }
    void refresh() {
        if (! value.isBeingEdited()) value.setText(juce::String(bpm()) + " BPM", juce::dontSendNotification);
        slider.setValue(bpm(), juce::dontSendNotification);
        metro.setToggleState(p.click, juce::dontSendNotification);
        for (juce::Component* c : std::initializer_list<juce::Component*>{&tap, &minus, &plus, &slider, &value}) c->setEnabled(! p.hostSync);
    }
    void paint(juce::Graphics& g) override {
        g.setColour(juce::Colour(0xff242c34));
        g.fillRoundedRectangle(getLocalBounds().toFloat(), 14.0f);
    }
    void resized() override {
        auto r = getLocalBounds().reduced(16);
        tap.setBounds(r.removeFromTop(36));
        r.removeFromTop(8);
        auto row = r.removeFromTop(72);
        minus.setBounds(row.removeFromLeft(64));
        plus.setBounds(row.removeFromRight(64));
        value.setBounds(row);
        slider.setBounds(r.removeFromTop(40));
        metro.setBounds(r.removeFromTop(40).reduced(60, 0));
        r.removeFromTop(48);   // room for the key and scale boxes
        done.setBounds(r.removeFromTop(32).reduced(120, 0));
    }
};

class Editor : public juce::AudioProcessorEditor, public juce::DragAndDropContainer, private juce::Timer {
public:
    Editor(Processor& proc) : AudioProcessorEditor(proc), p(proc) {
        for (auto* n : noteNames) keyBox.addItem(n, keyBox.getNumItems() + 1);
        scaleBox.addItemList({"Major", "Minor"}, 1);
        moodBox.addItemList({"Pop", "Emotional", "Jazz", "Lo-fi", "R&B", "Rock", "EDM", "Neo-soul", "Trap", "House", "Bossa", "Cinematic", "Retro funk", "80s synth-pop", "Silky R&B", "Acoustic love", "OPM retro ballad", "Heartfelt acoustic", "Gospel", "Blues", "Country", "Reggae", "Metal", "Punk", "K-pop", "Disco", "Reggaeton", "Afrobeats", "Folk"}, 1);
        lenBox.addItemList({"Full bar", "1 beat", "2 beats", "3 beats", "4 beats", "5 beats", "6 beats", "7 beats", "8 beats"}, 1);
        keyBox.setSelectedId(p.key + 1);
        scaleBox.setSelectedId(p.minor + 1);
        moodBox.setSelectedId(p.mood + 1);
                keyBox.onChange = [this] { p.checkpoint(); p.setKey(keyBox.getSelectedId() - 1); refresh(); };
        scaleBox.onChange = [this] { p.minor = scaleBox.getSelectedId() - 1; refresh(); };
        moodBox.onChange = [this] { p.mood = moodBox.getSelectedId() - 1; refresh(); };
        lenBox.onChange = [this] { p.checkpoint(); p.beats[slot()] = lenBox.getSelectedId() - 1; refresh(); };
        seventh.setToggleState(p.sevenths != 0, juce::dontSendNotification);
        seventh.onClick = [this] { p.sevenths = seventh.getToggleState(); refresh(); };
        generate.onClick = [this] { p.checkpoint(); p.generate(); popCards(); refresh(); };
        patBox.addItemList({"Held chords", "Strum", "Arpeggio", "Eighth pulse", "Quarter pulse", "Broken chords", "Expressive"}, 1);
        for (auto* d : {"I", "II", "III", "IV", "V", "VI", "VII"}) degBox.addItem(d, degBox.getNumItems() + 1);
        typeBox.addItemList({"Auto", "7th", "sus2", "sus4", "add9"}, 1);
        invBox.addItemList({"Root", "1st inv", "2nd inv", "3rd inv"}, 1);
        patBox.setSelectedId(p.pattern + 1);
        patBox.onChange = [this] { p.pattern = patBox.getSelectedId() - 1; };
        degBox.onChange = [this] { p.checkpoint(); p.custom[slot()] = -1; p.degree[slot()] = degBox.getSelectedId() - 1; refresh(); };
        typeBox.onChange = [this] { p.checkpoint(); p.custom[slot()] = -1; p.type[slot()] = typeBox.getSelectedId() - 1; refresh(); };
        invBox.onChange = [this] { p.checkpoint(); p.inv[slot()] = invBox.getSelectedId() - 1; refresh(); };
        lock.onClick = [this] { p.locked[slot()] = lock.getToggleState(); refresh(); };
        left.onClick = [this] { move(-1); };
        right.onClick = [this] { move(1); };
        play.setClickingTogglesState(true);
        play.setToggleState(p.playing, juce::dontSendNotification);
        play.onClick = [this] { p.playing = play.getToggleState(); };
        for (int i = 0; i < 8; ++i) {
            auto& b = pads[i];
            b.setColour(juce::TextButton::buttonOnColourId, juce::Colours::darkorange);
            b.onClick = [this, i] { sel = i; refresh(); };
            addAndMakeVisible(b);
        }
        for (juce::Component* c : std::initializer_list<juce::Component*>{&keyBox, &scaleBox, &moodBox, &lenBox, &seventh, &generate, &play, &chordDrag, &bassDrag, &melDrag, &soundBox, &bassBox, &melBox, &newMel, &tempBox, &favBox, &save, &vols[0], &vols[1], &vols[2], &patBox, &degBox, &typeBox, &invBox, &lock, &left, &right})
            addAndMakeVisible(c);
        soundBox.addItemList({"Sine", "E-Piano", "Pad", "Pluck", "Guitar", "Synth bass", "Piano", "Bell", "Synthwave", "Reese"}, 1);
        bassSoundBox.addItemList({"Bass: sine", "Bass: e-piano", "Bass: pad", "Bass: pluck", "Bass: guitar", "Bass: synth", "Bass: Piano", "Bass: Bell", "Bass: Synthwave", "Bass: Reese"}, 1);
        melSoundBox.addItemList({"Lead: sine", "Lead: e-piano", "Lead: pad", "Lead: pluck", "Lead: guitar", "Lead: synth", "Lead: Piano", "Lead: Bell", "Lead: Synthwave", "Lead: Reese"}, 1);
        drumBox.addItemList({"Drums off", "Pop beat", "Lo-fi beat", "R&B beat", "Rock beat", "EDM beat", "Trap beat", "House beat", "Bossa beat", "Neo-soul beat", "Cinematic beat", "Retro funk beat", "80s synth-pop beat", "Silky R&B beat", "Acoustic love beat", "OPM retro ballad beat", "Heartfelt acoustic beat", "Jazz beat", "Gospel beat", "Blues beat", "Country beat", "Reggae beat", "Metal beat", "Punk beat", "K-pop beat", "Disco beat", "Reggaeton beat", "Afrobeats beat", "Folk beat"}, 1);
        bassBox.addItemList({"Bass off", "Bass: whole", "Bass: root-5th", "Bass: eighths"}, 1);
        melBox.addItemList({"Melody off", "Melody: simple", "Melody: flowing", "Melody: sparse"}, 1);
        soundBox.onChange = [this] { p.sound = soundBox.getSelectedId() - 1; };
        bassBox.onChange = [this] { p.bassPat = bassBox.getSelectedId() - 1; };
        melBox.onChange = [this] { p.melPat = melBox.getSelectedId() - 1; };
        for (juce::Button* b : {(juce::Button*) &rollB, (juce::Button*) &gridB}) addAndMakeVisible(b);
        addChildComponent(notes);
        rollB.onClick = [this] { openGrid(false); };
        gridB.onClick = [this] { openGrid(true); };
        newMel.onClick = [this] { for (int i = 0; i < p.len[p.cur]; ++i) p.melOn[p.cur * 8 + i] = 0; p.seed = juce::Random::getSystemRandom().nextInt(100000); };
        const char* labels[] = {"Chords", "Bass", "Melody", "Drums"};
        for (int i = 0; i < 4; ++i) {
            vols[i].setSliderStyle(juce::Slider::LinearBar);
            vols[i].setRange(0.0, 1.0, 0.01);
            vols[i].textFromValueFunction = [n = juce::String(labels[i])](double v) { return n + " " + juce::String((int) std::round(v * 100)) + "%"; };
            vols[i].onValueChange = [this, i] { p.vol[i] = (float) vols[i].getValue(); };
        }
        tempBox.setTextWhenNothingSelected("Templates");
        for (auto& t : templates) tempBox.addItem(t.name, tempBox.getNumItems() + 1);
        tempBox.onChange = [this] {
            const int id = tempBox.getSelectedId();
            if (id == 0) return;
            const auto& t = templates[id - 1];
            p.checkpoint(); p.minor = t.minor; p.len[p.cur] = t.length; p.sevenths = t.sevenths; p.mood = 0;
            for (int i = 0; i < 8; ++i) { const int n = p.cur * 8 + i; p.degree[n] = t.deg[i]; p.type[n] = 0; p.inv[n] = 0; p.locked[n] = false; p.custom[n] = -1; p.beats[n] = 0; p.clearEdits(n); }
            sync();
        };
        favBox.setTextWhenNothingSelected("Favorites");
        favBox.onChange = [this] {
            const int id = favBox.getSelectedId();
            juce::MemoryBlock data;
            if (id > 0 && favFiles[id - 1].loadFileAsData(data)) { p.checkpoint(); p.setStateInformation(data.getData(), (int) data.getSize()); sync(); }
        };
        save.onClick = [this] {
            juce::String n = juce::String(noteNames[p.key]) + (p.minor ? " minor -" : " major -");
            for (int i = 0; i < p.len[p.cur]; ++i) n << " " << p.name(p.cur * 8 + i);
            juce::MemoryBlock data;
            p.getStateInformation(data);
            favoritesFolder().getNonexistentChildFile(juce::File::createLegalFileName(n), ".chordgen").replaceWithData(data.getData(), data.getSize());
            listFavorites();
        };
        setLookAndFeel(look.operator->());
        for (auto* b : {&editB, &back, &exportB}) addAndMakeVisible(b);
        generate.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff115e59));
        moodBox.setColour(juce::ComboBox::backgroundColourId, juce::Colour(0xff5b2333));
        exportB.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff0f766e));
        back.onClick = [this] { p.rewind = true; };
        
        exportB.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser>("Choose a folder for MIDI, WAV and PDF");
            chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                [this](const juce::FileChooser& fc) {
                    const auto dir = fc.getResult();
                    if (! dir.isDirectory()) return;
                    for (int part = 0; part < 4; ++part) {
                        const auto f = p.writeMidi(part);
                        f.copyFileTo(dir.getNonexistentChildFile(f.getFileNameWithoutExtension(), ".mid"));
                    }
                    p.writeWav(dir.getNonexistentChildFile("ChordGen", ".wav"));
                    p.writePdf(dir.getNonexistentChildFile("ChordGen-sheet", ".pdf"));
                });
        };
        bassSoundBox.onChange = [this] { p.bassSound = bassSoundBox.getSelectedId() - 1; };
        melSoundBox.onChange = [this] { p.melSound = melSoundBox.getSelectedId() - 1; };
        drumBox.onChange = [this] { p.drums = drumBox.getSelectedId() - 1; };
        styleBox.setTextWhenNothingSelected("Style");
        styleBox.addItemList({"Pop", "Lo-fi", "R&B", "Rock", "EDM", "Neo-soul", "Trap", "House", "Bossa", "Cinematic", "Retro funk", "80s synth-pop", "Silky R&B", "Acoustic love", "OPM retro ballad", "Heartfelt acoustic", "Jazz", "Gospel", "Blues", "Country", "Reggae", "Metal", "Punk", "K-pop", "Disco", "Reggaeton", "Afrobeats", "Folk"}, 1);
        styleBox.onChange = [this] {
            const int i = styleBox.getSelectedId() - 1;
            if (i < 0) return;
            // mood, 7ths, rhythm, bass, chord sound, bass sound, beat, hats
            static const int st[28][8] = {{0,0,4,1,6,0,1,1},{3,1,0,1,1,0,2,5},{4,1,3,2,2,5,3,1},{5,0,1,3,4,4,4,1},{6,0,3,3,8,5,5,3},{7,1,6,4,1,4,9,5},{8,0,2,1,7,9,6,6},{9,1,3,5,8,5,7,3},{10,1,5,2,4,0,8,4},{11,0,0,1,2,0,10,2},{12,1,3,4,4,4,11,4},{13,0,3,3,8,5,12,1},{14,1,0,1,1,0,13,5},{15,0,1,1,4,0,14,2},{16,0,4,2,6,4,15,1},{17,0,5,1,4,4,16,2},{2,1,0,3,6,0,17,5},{18,1,4,2,1,0,18,5},{19,1,4,3,4,0,19,5},{20,0,1,2,4,4,20,1},{21,0,4,4,3,5,21,3},{22,0,3,3,8,5,22,4},{23,0,3,3,4,4,23,1},{24,1,3,4,8,5,24,4},{25,1,3,5,8,5,25,3},{26,0,3,4,3,5,26,1},{27,0,2,4,3,0,27,4},{28,0,5,2,4,0,28,1}};
            p.checkpoint();
            p.mood = st[i][0]; p.sevenths = st[i][1]; p.pattern = st[i][2]; p.bassPat = st[i][3];
            p.sound = st[i][4]; p.bassSound = st[i][5]; p.drums = st[i][6]; p.hat = st[i][7];
            p.generate();
            sync();
        };
        const char* tabNames[] = {"Verse", "Chorus", "Bridge"};
        for (int i = 0; i < 3; ++i) {
            tabs[i].setButtonText(tabNames[i]);
            tabs[i].setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff0f766e));
            tabs[i].onClick = [this, i] { p.cur = i; refresh(); };
            addAndMakeVisible(tabs[i]);
        }
        songB.onClick = [this] { p.song = songB.getToggleState(); };
        undoB.onClick = [this] { p.step(p.undos, p.redos); sync(); };
        redoB.onClick = [this] { p.step(p.redos, p.undos); sync(); };
        for (juce::Component* c : std::initializer_list<juce::Component*>{&songB, &undoB, &redoB, &piano, &styleBox, &drumBox, &bassSoundBox, &melSoundBox, &drumDrag, &vols[3]})
            addAndMakeVisible(c);
        for (juce::Component* c : std::initializer_list<juce::Component*>{&guitar, &entry, &addB, &removeB, &prompt, &aiB, &keyEntry})
            addAndMakeVisible(c);
        for (juce::Component* c : std::initializer_list<juce::Component*>{&copyB, &pasteB, &dupB, &splitB, &mergeB, &lyricBox, &orderBox}) addAndMakeVisible(c);
        lyricBox.setTextToShowWhenEmpty("Lyrics for this chord", juce::Colours::grey);
        lyricBox.onTextChange = [this] { p.lyric[slot()] = lyricBox.getText(); };
        orderBox.setTextToShowWhenEmpty("Song: VCVCBC", juce::Colours::grey);
        orderBox.setInputRestrictions(8, "VCBvcb");
        orderBox.onReturnKey = [this] {
            const auto t = orderBox.getText().toUpperCase();
            if (t.isEmpty()) return;
            p.checkpoint();
            for (int i = 0; i < t.length(); ++i) p.order[i] = t[i] == 'V' ? 0 : t[i] == 'C' ? 1 : 2;
            p.orderLen = t.length();
        };
        copyB.onClick = [this] { copied = p.cur; };
        pasteB.onClick = [this] {
            if (copied < 0 || copied == p.cur) return;
            p.checkpoint();
            for (int i = 0; i < 8; ++i) copySlot(copied * 8 + i, p.cur * 8 + i);
            p.len[p.cur] = p.len[copied].load(); refresh();
        };
        dupB.onClick = [this] { if (p.len[p.cur] < 8) { p.checkpoint(); duplicate(); refresh(); } };
        splitB.onClick = [this] {
            const int beats = (int) p.chordLen(slot());
            if (p.len[p.cur] >= 8 || beats < 2) return;
            p.checkpoint(); duplicate();
            p.beats[slot()] = beats / 2; p.beats[slot() + 1] = beats - beats / 2; p.lyric[slot() + 1].clear(); refresh();
        };
        mergeB.onClick = [this] {
            const int beats = (int) (p.chordLen(slot()) + p.chordLen(slot() + (sel < 7 ? 1 : 0)));
            if (sel + 1 >= p.len[p.cur] || beats > 8) return;
            p.checkpoint();
            p.beats[slot()] = beats;
            p.lyric[slot()] = (p.lyric[slot()] + " " + p.lyric[slot() + 1]).trim();
            for (int i = slot() + 1; i < p.cur * 8 + p.len[p.cur] - 1; ++i) p.swapChords(i, i + 1);
            --p.len[p.cur]; refresh();
        };
        entry.setTextToShowWhenEmpty("Type a chord, e.g. F#m7b5 + Enter", juce::Colours::grey);
        entry.onReturnKey = [this] {
            const int u = parseChord(entry.getText());
            if (u < 0) { entry.setText("", false); return; }
            p.checkpoint(); p.custom[slot()] = u; p.inv[slot()] = 0; entry.setText("", false); refresh();
        };
        addB.onClick = [this] {
            const int n = p.len[p.cur], base = p.cur * 8;
            if (n >= 8) return;
            p.checkpoint();
            for (auto* a : {p.degree, p.type, p.inv, p.custom, p.beats}) a[base + n] = a[base + n - 1].load();
            p.locked[base + n] = false;
            p.len[p.cur] = n + 1; sel = n; refresh();
        };
        removeB.onClick = [this] {
            const int n = p.len[p.cur], base = p.cur * 8;
            if (n <= 1) return;
            p.checkpoint();
            for (int j = sel; j < n - 1; ++j) p.swapChords(base + j, base + j + 1);
            p.len[p.cur] = n - 1; refresh();
        };
        prompt.setTextToShowWhenEmpty("Describe a vibe, e.g. sad lo-fi night", juce::Colours::grey);
        keyEntry.setTextToShowWhenEmpty("Anthropic API key", juce::Colours::grey);
        keyEntry.setPasswordCharacter('*');
        keyEntry.setText(keyFile().loadFileAsString(), false);
        keyEntry.onTextChange = [this] { keyFile().replaceWithText(keyEntry.getText().trim()); };
        aiB.onClick = [this] {
            const auto k = keyEntry.getText().trim(), vibe = prompt.getText().trim();
            if (k.isEmpty()) { open = true; setSize(1040, 720); keyEntry.grabKeyboardFocus(); return; }
            if (vibe.isEmpty()) return;
            aiB.setEnabled(false); aiB.setButtonText("...");
            juce::Component::SafePointer<Editor> safe(this);
            juce::Thread::launch([safe, k, vibe] {
                const auto text = askClaude(k, vibe);
                juce::MessageManager::callAsync([safe, text] { if (auto* e = safe.getComponent()) e->apply(text); });
            });
        };
        hatBox.addItemList({"Hats: eighths", "Hats: quarters", "Hats: offbeat", "Hats: sixteenths", "Hats: shuffle", "Hats: rolls"}, 1);
        hatBox.onChange = [this] { p.hat = hatBox.getSelectedId(); refresh(); };
        for (auto* b : {&patBox, &bassBox, &melBox, &drumBox}) b->onChange = [this, b] {
            auto& target = b == &patBox ? p.pattern : b == &bassBox ? p.bassPat : b == &melBox ? p.melPat : p.drums;
            target = b->getSelectedId() - 1; refresh();
        };
        DragPad* tiles[] = {&chordDrag, &bassDrag, &melDrag, &drumDrag};
        for (int i = 0; i < 4; ++i) tiles[i]->click = [this, i] { panel = i; open = true; setSize(1040, 720); sync(); slideIn(); };
        prevB.onClick = [this] { cycle(-1); };
        nextB.onClick = [this] { cycle(1); };
        muteB.onClick = [this] { p.vol[panel] = muteB.getToggleState() ? 0.0f : 0.8f; sync(); };
        xy.change = [this] { p.cx[panel] = xy.x; p.vol[panel] = xy.y; vols[panel].setValue(xy.y, juce::dontSendNotification); refresh(); };
        const char* knobNames[] = {"Space", "Tone", "Drive"};
        for (int i = 0; i < 3; ++i) {
            knobs[i].setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            knobs[i].setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
            knobs[i].setRange(0.0, 1.0, 0.01);
            knobs[i].onValueChange = [this, i] { (i == 0 ? p.space : i == 1 ? p.toneAmt : p.drive)[panel] = (float) knobs[i].getValue(); };
            knobLabels[i].setText(knobNames[i], juce::dontSendNotification);
            knobLabels[i].setJustificationType(juce::Justification::centred);
        }
        for (juce::Component* c : std::initializer_list<juce::Component*>{&hatBox, &prevB, &nextB, &muteB, &xy, &view, &knobs[0], &knobs[1], &knobs[2], &knobLabels[0], &knobLabels[1], &knobLabels[2]})
            addChildComponent(c);
        addAndMakeVisible(strip); addChildComponent(hats);
        hats.part = 3; hats.hats = true;
        hats.names = {"Eighths", "Quarters", "Offbeat", "16ths", "Shuffle", "Rolls"};
        hats.pick = [this](int v) { p.checkpoint(); p.hat = v; for (auto& d : p.drumOn) d = 0; refresh(); };
        strip.pick = [this](int v) {
            p.checkpoint();
            auto& target = panel == 0 ? p.pattern : panel == 1 ? p.bassPat : panel == 2 ? p.melPat : p.drums;
            target = v;
            if (panel == 2) for (auto& m : p.melOn) m = 0;
            if (panel == 3) for (auto& d : p.drumOn) d = 0;
            refresh();
        };
        for (auto* b : {&rootBox, &qualBox}) addAndMakeVisible(b);
        for (auto* n : noteNames) rootBox.addItem(n, rootBox.getNumItems() + 1);
        for (auto& q : qualities) qualBox.addItem(*q.name ? q.name : "maj", qualBox.getNumItems() + 1);
        for (auto* b : {&rootBox, &qualBox}) b->onChange = [this] {
            p.checkpoint();
            p.custom[slot()] = (rootBox.getSelectedId() - 1) * 32 + qualBox.getSelectedId() - 1;
            p.inv[slot()] = 0;
            refresh();
        };
        addChildComponent(ghostB);
        ghostB.setButtonText("MIDI out: drums only (GhostKit)");
        ghostB.onClick = [this] { p.drumsOnly = ghostB.getToggleState(); };
        addChildComponent(tempo);
        tempo.addAndMakeVisible(keyBox);
        tempo.addAndMakeVisible(scaleBox);
        tempoB.onClick = [this] { tempo.setVisible(! tempo.isVisible()); tempo.refresh(); tempo.toFront(false); };
        addAndMakeVisible(tempoB);
        startTimerHz(30);
        listFavorites();
        sync();
        setSize(1040, 720);
    }
    ~Editor() override { setLookAndFeel(nullptr); }
    juce::Rectangle<int> timeline() const { return {0, 0, 0, 0}; }
    void paint(juce::Graphics& g) override {
        g.fillAll(ink);
        g.setColour(::panel);
        g.fillRoundedRectangle(8.0f, 100.0f, 480.0f, 268.0f, 14.0f);
        g.fillRoundedRectangle(500.0f, 8.0f, 532.0f, 704.0f, 14.0f);
        g.setColour(juce::Colours::white);
        g.setFont(24.0f);
        g.drawText("ChordGen", 14, 10, 130, 36, juce::Justification::centredLeft);
    }
    void resized() override {
        auto show = [](juce::Component& c, juce::Rectangle<int> to) { c.setVisible(true); c.setBounds(to); };
        for (juce::Component* c : std::initializer_list<juce::Component*>{&editB, &songB, &tempBox, &favBox, &left, &right, &copyB, &pasteB, &dupB, &splitB, &mergeB,
                &entry, &lyricBox, &orderBox, &piano, &guitar, &degBox, &typeBox, &invBox, &lock, &seventh, &moodBox, &newMel, &save, &prompt, &aiB, &keyEntry,
                &patBox, &bassBox, &melBox, &drumBox, &hatBox, &view, &rollB, &gridB, &notes.close, &vols[0], &vols[1], &vols[2], &vols[3]})
            c->setVisible(false);
        show(tempoB, {146, 12, 230, 32}); tempo.setBounds(68, 56, 360, 320);
        show(keyBox, {16, 220, 160, 32}); show(scaleBox, {184, 220, 160, 32}); show(undoB, {380, 12, 48, 32}); show(exportB, {432, 12, 56, 32});
        for (int i = 0; i < 3; ++i) show(tabs[i], {8 + i * 160, 56, 156, 36});
        const int h = p.len[p.cur] > 4 ? 100 : 204;
        for (int i = 0; i < 8; ++i) {
            pads[i].setBounds(16 + (i % 4) * 116, 108 + (i / 4) * h, 116, h);
            pads[i].setVisible(i < p.len[p.cur]);
        }
        show(rootBox, {16, 322, 90, 36}); show(qualBox, {110, 322, 110, 36}); show(lenBox, {224, 322, 110, 36});
        show(removeB, {338, 322, 70, 36}); show(addB, {412, 322, 70, 36});
        DragPad* tiles[] = {&chordDrag, &bassDrag, &melDrag, &drumDrag};
        for (int i = 0; i < 4; ++i) show(*tiles[i], {8 + i * 121, 376, 117, 84});
        show(generate, {8, 468, 156, 44}); show(moodBox, {168, 468, 156, 44}); show(styleBox, {328, 468, 160, 44});
        show(back, {120, 648, 100, 56}); show(play, {230, 640, 140, 68});

        juce::ComboBox* sounds[] = {&soundBox, &bassSoundBox, &melSoundBox, &drumBox};
        for (int i = 0; i < 4; ++i) sounds[i]->setVisible(i < 3 && panel == i);
        prevB.setVisible(false); nextB.setVisible(false);
        hats.setVisible(panel == 3);
        juce::Rectangle<int> area(508, 16, 516, 690);
        auto head = area.removeFromTop(36);
        show(muteB, head.removeFromRight(130));
        ghostB.setVisible(panel == 3);
        ghostB.setToggleState(p.drumsOnly, juce::dontSendNotification);
        if (panel == 3) ghostB.setBounds(head.reduced(4, 0));
        if (panel < 3) {
            show(prevB, head.removeFromLeft(40)); show(nextB, head.removeFromRight(40));
            show(*sounds[panel], head.reduced(4, 0));
        }
        area.removeFromTop(6);
        strip.cols = panel == 3 ? 7 : 0;
        show(strip, area.removeFromTop(panel == 3 ? 4 * 48 : 64));
        area.removeFromTop(6);
        if (panel == 3) { show(hats, area.removeFromTop(52)); area.removeFromTop(6); }
        show(xy, area.removeFromTop(140));
        auto dials = area.removeFromTop(66), names = area.removeFromTop(18);
        for (int i = 0; i < 3; ++i) { show(knobs[i], dials.removeFromLeft(172)); show(knobLabels[i], names.removeFromLeft(172)); }
        notes.drums = panel == 3;
        notes.setVisible(panel == 2);
        knobLabels[2].setText(panel == 3 ? "Punch" : "Drive", juce::dontSendNotification);
        notes.setBounds(area.withTrimmedTop(4));

        const juce::StringArray lists[] = {{"Held", "Strum", "Arpeggio", "Eighths", "Quarters", "Broken", "Expressive"},
            {"Whole", "Root-5th", "Eighths", "Syncopated", "Octaves"}, {"Simple", "Flowing", "Sparse"},
            {"Pop", "Lo-fi", "R&B", "Rock", "EDM", "Trap", "House", "Bossa", "Neo-soul", "Cinematic", "Retro funk", "80s synth-pop", "Silky R&B", "Acoustic love", "OPM retro ballad", "Heartfelt acoustic", "Jazz", "Gospel", "Blues", "Country", "Reggae", "Metal", "Punk", "K-pop", "Disco", "Reggaeton", "Afrobeats", "Folk"}};
        strip.part = panel; strip.names = lists[panel];
        strip.chosen = panel == 0 ? p.pattern.load() : panel == 1 ? p.bassPat.load() : panel == 2 ? p.melPat.load() : p.drums.load();
        hats.chosen = p.hat;
        strip.slot = hats.slot = slot();
        strip.repaint(); hats.repaint();
    }
    void cycle(int by) {
        juce::ComboBox* boxes[] = {&soundBox, &bassSoundBox, &melSoundBox, &drumBox};
        auto& b = *boxes[panel];
        const int n = b.getNumItems();
        b.setSelectedId((b.getSelectedId() - 1 + by + n) % n + 1);
    }
    void timerCallback() override {
        tempoB.setButtonText(juce::String(juce::roundToInt(p.lastBpm.load())) + " BPM  |  " + noteNames[p.key] + (p.minor ? " minor" : " major"));
        if (tempo.isVisible()) tempo.refresh();
        for (int i = 0; i < 8; ++i) {
            auto& c = pads[i];
            const bool now = p.nowBar == p.cur * 8 + i;
            const float target = now ? 1.0f : 0.0f;
            c.glow += (target - c.glow) * 0.3f;
            c.progress = now ? p.progress.load() : 0.0f;
            c.pop = juce::jmax(0.0f, c.pop - 0.12f);
            c.repaint();
        }
        play.wave = std::fmod(play.wave + 0.04f, 1.0f);
        play.repaint();
        repaint(timeline());
    }
    void popCards() { for (int i = 0; i < 8; ++i) pads[i].pop = 1.0f + i * 0.15f; }
    void slideIn() {}
private:
    Processor& p;   // must stay first: members below (tempo) are built from it
    void listFavorites() {
        favFiles = favoritesFolder().findChildFiles(juce::File::findFiles, false, "*.chordgen");
        favBox.clear(juce::dontSendNotification);
        for (auto& f : favFiles) favBox.addItem(f.getFileNameWithoutExtension(), favBox.getNumItems() + 1);
    }
    void sync() {
        auto set = [](juce::ComboBox& b, int id) { b.setSelectedId(id, juce::dontSendNotification); };
        set(keyBox, p.key + 1); set(scaleBox, p.minor + 1); set(moodBox, p.mood + 1); 
        set(drumBox, p.drums + 1); set(bassSoundBox, p.bassSound + 1); set(melSoundBox, p.melSound + 1);
        songB.setToggleState(p.song != 0, juce::dontSendNotification);
        set(hatBox, p.hat);
        set(patBox, p.pattern + 1); set(soundBox, p.sound + 1); set(bassBox, p.bassPat + 1); set(melBox, p.melPat + 1);
        seventh.setToggleState(p.sevenths != 0, juce::dontSendNotification);
        for (int i = 0; i < 4; ++i) vols[i].setValue(p.vol[i], juce::dontSendNotification);
        refresh();
    }
    void refresh() {
        sel = juce::jmin(sel, p.len[p.cur] - 1);
        for (int i = 0; i < 8; ++i) {
            pads[i].setButtonText(p.name(p.cur * 8 + i));
            pads[i].getProperties().set("locked", p.locked[p.cur * 8 + i].load());
            pads[i].repaint();
            pads[i].setToggleState(i == sel, juce::dontSendNotification);
            pads[i].setVisible(i < p.len[p.cur]);
        }
        if (const int u = parseChord(p.name(slot()).upToFirstOccurrenceOf("/", false, false)); u >= 0) {
            rootBox.setSelectedId((u % 384) / 32 + 1, juce::dontSendNotification);
            qualBox.setSelectedId(u % 32 + 1, juce::dontSendNotification);
        }
        lyricBox.setText(p.lyric[slot()], false);
        notes.slot = slot(); notes.repaint();
        juce::String o;
        for (int i = 0; i < p.orderLen; ++i) o << juce::String("VCB").substring(p.order[i], p.order[i] + 1);
        orderBox.setText(o, false);
        degBox.setSelectedId(p.degree[slot()] + 1, juce::dontSendNotification);
        typeBox.setSelectedId(p.type[slot()] + 1, juce::dontSendNotification);
        invBox.setSelectedId(p.inv[slot()] + 1, juce::dontSendNotification);
        lock.setToggleState(p.locked[slot()], juce::dontSendNotification);
        for (int i = 0; i < 3; ++i) tabs[i].setToggleState(i == p.cur, juce::dontSendNotification);
        piano.c = p.chord(slot());
        guitar.c = piano.c;
        guitar.repaint();
        lenBox.setSelectedId(p.beats[slot()] + 1, juce::dontSendNotification);
        piano.repaint();
        if (panel >= 0) {
            view.b = p.bar(slot(), panel, 0);
            view.len = p.chordLen(slot());
            view.repaint();
            xy.x = p.cx[panel]; xy.y = p.vol[panel]; xy.repaint();
            knobs[0].setValue(p.space[panel], juce::dontSendNotification);
            knobs[1].setValue(p.toneAmt[panel], juce::dontSendNotification);
            knobs[2].setValue(p.drive[panel], juce::dontSendNotification);
            muteB.setToggleState(p.vol[panel] <= 0, juce::dontSendNotification);
        }
        resized();
        repaint();
    }
    void apply(const juce::String& text) {
        aiB.setEnabled(true); aiB.setButtonText("AI");
        juce::Array<int> found;
        for (auto& t : juce::StringArray::fromTokens(text, " \n|,-", ""))
            if (const int u = parseChord(t); u >= 0 && found.size() < 8) found.add(u);
        if (found.isEmpty()) { aiB.setButtonText("Failed"); return; }
        p.checkpoint();
        for (int i = 0; i < found.size(); ++i) { const int s = p.cur * 8 + i; p.custom[s] = found[i]; p.inv[s] = 0; p.beats[s] = 0; p.locked[s] = false; }
        p.len[p.cur] = found.size(); sel = 0; popCards(); refresh();
    }
    int slot() const { return p.cur * 8 + sel; }
    juce::TextButton rollB {"Piano roll"}, gridB {"Drum grid"};
    juce::ComboBox rootBox, qualBox;
    juce::TextButton tempoB;
    juce::ToggleButton ghostB;
    TempoPanel tempo {p};
    Strip strip {static_cast<Processor&> (processor)}, hats {static_cast<Processor&> (processor)};
    NoteGrid notes {static_cast<Processor&> (processor)};
    void openGrid(bool d) {
        notes.drums = d; notes.slot = slot();
        notes.setVisible(true); notes.toFront(false); notes.repaint();
    }
    void copySlot(int from, int to) {
        for (auto* a : {p.degree, p.type, p.inv, p.custom, p.beats}) a[to] = a[from].load();
        p.locked[to] = p.locked[from].load();
        p.lyric[to] = p.lyric[from];
        for (int k = 0; k < 16; ++k) p.mel[to][k] = p.mel[from][k].load();
        for (int d = 0; d < 3; ++d) p.hits[to][d] = p.hits[from][d].load();
        p.melOn[to] = p.melOn[from].load(); p.drumOn[to] = p.drumOn[from].load();
    }
    void duplicate() {
        for (int i = p.cur * 8 + p.len[p.cur]; i > slot() + 1; --i) p.swapChords(i - 1, i);
        copySlot(slot(), slot() + 1);
        ++p.len[p.cur];
    }
    void move(int by) {
        const int to = sel + by;
        if (to < 0 || to >= p.len[p.cur]) return;
        p.checkpoint();
        p.swapChords(p.cur * 8 + sel, p.cur * 8 + to);
        sel = to;
        refresh();
    }
    int sel = 0;
    juce::ComboBox patBox, degBox, typeBox, invBox;
    juce::ToggleButton lock {"Lock"};
    juce::TextButton left {"<"}, right {">"};
    juce::ComboBox keyBox, scaleBox, moodBox, lenBox;
    juce::ToggleButton seventh {"7ths"};
    juce::TextButton generate {"New chords"}, editB {"Edit"}, back {"|<"}, exportB {"Export"};
    PlayButton play;
    ChordCard pads[8];
    juce::SharedResourcePointer<Look> look;
    std::unique_ptr<juce::FileChooser> chooser;
    bool open = true;
    DragPad chordDrag {p, 0, "Chords"}, bassDrag {p, 1, "Bass"}, melDrag {p, 2, "Melody"};
    juce::ComboBox soundBox, bassBox, melBox, tempBox, favBox;
    juce::TextButton newMel {"New melody"}, save {"Save favorite"};
    juce::Slider vols[4], knobs[3];
    juce::Label knobLabels[3];
    juce::ComboBox hatBox;
    juce::TextButton prevB {"<"}, nextB {">"};
    juce::ToggleButton muteB {"Mute this part"};
    XY xy;
    PatternView view;
    int panel = 0;
    Guitar guitar;
    juce::TextEditor entry, prompt, keyEntry;
    juce::TextButton addB {"+"}, removeB {"-"}, aiB {"AI"};
    DragPad drumDrag {p, 3, "Drums"};
    Piano piano;
    juce::ComboBox styleBox, drumBox, bassSoundBox, melSoundBox;
    juce::TextButton tabs[3], undoB {"Undo"}, redoB {"Redo"};
    juce::TextButton copyB {"Copy part"}, pasteB {"Paste part"}, dupB {"Duplicate"}, splitB {"Split"}, mergeB {"Merge"};
    juce::TextEditor lyricBox, orderBox;
    int copied = -1;
    juce::ToggleButton songB {"Song"};
    juce::Array<juce::File> favFiles;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
