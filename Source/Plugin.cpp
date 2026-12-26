#include <juce_audio_utils/juce_audio_utils.h>
#include "Dsp.h"
#include "BinaryData.h"

enum { SPEED, TOL, TRANS, CORR, FORM, VIB, HUMAN, STYLE, KEY, SCALE, NOTES, ON,
       EQ, REV, DLY, CHO, COMP, EQL, REVL, DLYL, CHOL, COMPL, NP };
static const char* IDS[NP] = {"speed","tol","trans","corr","formant","vib","human","style","key","scale","notes","on",
    "eq","rev","dly","cho","comp","eqlv","revlv","dlylv","cholv","complv"};
static const juce::StringArray KEYS {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
static const juce::StringArray SCALES {"Mayor","Menor natural","Menor armonica","Menor melodica","Cromatica","Pentatonica mayor","Pentatonica menor","Blues","Personalizada"};
static const juce::StringArray STYLES {"Natural","Smooth","Fast","Hard Tune","Robotic"};
static const int MASKS[8] = {0xAB5, 0x5AD, 0x9AD, 0xAAD, 0xFFF, 0x295, 0x4A9, 0x4E9};

struct Preset { const char* name; int speed, tol, trans, corr, form, vib, human, style, fx; }; // fx bits: eq,rev,dly,cho,comp
static const Preset PR[20] = {
 {"Natural",35,20,90,70,0,100,50,0,0},{"Perfect Voice",70,5,60,95,0,90,15,1,17},{"Hard Tune",100,0,0,100,0,0,0,3,17},
 {"Rap Tune",85,5,20,100,0,40,5,2,17},{"Trap Voice",100,0,10,100,0,20,0,3,23},{"R&B Smooth",55,10,110,85,0,120,35,1,19},
 {"Pop Vocal",65,10,60,90,5,100,25,0,19},{"Reggaeton",90,0,25,100,0,30,0,2,21},{"Melodic Rap",88,3,30,100,0,50,10,2,23},
 {"Fast Tune",90,0,15,100,0,60,5,2,16},{"Slow Tune",20,25,150,65,0,100,60,0,0},{"Robotic",100,0,0,100,0,0,0,4,24},
 {"Deep Voice",60,10,60,90,-60,80,20,1,17},{"Bright Voice",60,10,60,90,35,100,20,0,1},{"Female Smooth",45,15,100,80,0,110,40,1,19},
 {"Male Smooth",45,15,100,80,-10,100,40,1,19},{"Vocal FX",100,0,0,100,50,0,0,4,14},{"Epic Voice",60,8,80,90,-20,130,20,1,31},
 {"Studio Pro",50,12,70,85,0,100,30,0,17},{"Ultimate",75,5,45,95,0,90,15,2,19}};

static juce::AudioProcessorValueTreeState::ParameterLayout layout() {
    juce::AudioProcessorValueTreeState::ParameterLayout l;
    auto num = [&] (int i, float lo, float hi, float def) {
        l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID {IDS[i], 1}, IDS[i], lo, hi, def)); };
    auto pick = [&] (int i, const juce::StringArray& c) {
        juce::StringArray u; for (auto& s : c) u.add (juce::String::fromUTF8 (s.toRawUTF8()));
        l.add (std::make_unique<juce::AudioParameterChoice> (juce::ParameterID {IDS[i], 1}, IDS[i], u, 0)); };
    num (SPEED,0,100,35); num (TOL,0,100,20); num (TRANS,0,200,90); num (CORR,0,100,70);
    num (FORM,-100,100,0); num (VIB,0,200,100); num (HUMAN,0,100,50);
    pick (STYLE, STYLES); pick (KEY, KEYS); pick (SCALE, {"Mayor","Menor natural","Menor armonica","Menor melodica","Cromatica","Pentatonica mayor","Pentatonica menor","Blues","Personalizada"});
    num (NOTES,0,4095,4095); num (ON,0,1,1);
    for (int i = EQ; i <= COMP; ++i) num (i,0,1,0);
    for (int i = EQL; i <= COMPL; ++i) num (i,0,1,0.35f);
    return l;
}

struct Processor : juce::AudioProcessor {
    juce::AudioProcessorValueTreeState state {*this, nullptr, "DAT", layout()};
    std::atomic<float>* p[NP];
    std::atomic<float> hz {0}, inLv {0}, outLv {0}, cents {0};
    std::atomic<int> detected {-1}, target {-1};
    Tuner tuner; int program = 0;
    double shift = 0, glide = 0, slow = 0, goal = 0, held = 0; bool voiced = false, pedal = false;
    bool keys[128] {}, sustained[128] {};
    juce::IIRFilter eq[2]; juce::Reverb reverb; juce::dsp::Chorus<float> chorus; juce::dsp::Compressor<float> comp;
    std::vector<float> delay[2]; int dpos = 0;

    Processor() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo(), true)
                                                   .withOutput ("Out", juce::AudioChannelSet::stereo(), true)) {
        for (int i = 0; i < NP; ++i) p[i] = state.getRawParameterValue (IDS[i]);
    }
    float v (int i) const { return p[i]->load(); }
    void set (int i, float x) { auto* q = state.getParameter (IDS[i]); q->setValueNotifyingHost (q->convertTo0to1 (x)); }
    int mask() const {
        const int sc = (int) v(SCALE);
        if (sc == 8) return (int) v(NOTES);
        const int k = (int) v(KEY), m = MASKS[sc];
        return ((m << k) | (m >> (12 - k))) & 0xFFF;
    }

    bool isBusesLayoutSupported (const BusesLayout& b) const override {
        auto o = b.getMainOutputChannelSet();
        return o == b.getMainInputChannelSet() && (o == juce::AudioChannelSet::mono() || o == juce::AudioChannelSet::stereo());
    }
    void prepareToPlay (double sr, int block) override {
        tuner.prepare (sr); setLatencySamples (tuner.latency);
        juce::dsp::ProcessSpec spec {sr, (juce::uint32) block, (juce::uint32) juce::jmax (1, getTotalNumOutputChannels())};
        chorus.prepare (spec); comp.prepare (spec); reverb.setSampleRate (sr); reverb.reset();
        for (auto& f : eq) { f.reset(); f.setCoefficients (juce::IIRCoefficients::makeHighShelf (sr, 4500, 0.7, 2.0f)); }
        for (auto& d : delay) d.assign ((size_t) (sr * 0.33), 0.f);
        dpos = 0; shift = glide = slow = goal = held = 0; voiced = false;
    }
    void releaseResources() override {}

    void analyse() {
        const double dt = tuner.hop / tuner.sr;
        hz = tuner.f0;
        if (tuner.f0 <= 0) { voiced = false; detected = -1; target = -1; goal = 0; cents = 0; return; }
        const double m = 69.0 + 12.0 * std::log2 (tuner.f0 / 440.0);
        const int near = juce::roundToInt (m), allowed = mask();
        double t = -1, best = 99;
        for (int i = 0; i < 128; ++i)               // MIDI reference wins over the scale
            if (keys[i] || sustained[i]) {
                const double c = i + 12.0 * std::round ((m - i) / 12.0);
                if (std::abs (c - m) < best) { best = std::abs (c - m); t = c; }
            }
        if (t < 0)
            for (int i = near - 12; i <= near + 12; ++i)
                if ((allowed >> (((i % 12) + 12) % 12)) & 1)
                    if (std::abs (i - m) < best) { best = std::abs (i - m); t = i; }
        if (t < 0) t = m;                           // every note disabled
        const int style = (int) v(STYLE);
        const bool hard = style >= 3;
        if (! voiced || std::abs (m - slow) > 1.5) { slow = m; glide = t; held = 0; voiced = true; }
        slow += (m - slow) * (1.0 - std::exp (-dt / 0.15));
        const double trans = style == 4 ? 0.0 : v(TRANS) * 0.001;
        glide = trans > 0 ? glide + (t - glide) * (1.0 - std::exp (-dt * 3.0 / trans)) : t;
        held = std::abs (t - glide) < 0.1 ? held + dt : 0;
        const double base = hard ? m : slow, tol = hard ? 0.0 : v(TOL) * 0.01;
        double err = glide - base;
        err = std::abs (err) <= tol ? 0.0 : err - std::copysign (tol, err);
        const double vib = hard ? (style == 4 ? m - t : 0.0) : (m - slow) * (v(VIB) * 0.01 - 1.0);
        goal = err * v(CORR) * 0.01 + (style == 4 ? 0.0 : vib);
        const double factor[5] = {1.5, 1.2, 0.5, 0.0, 0.0};
        double tau = factor[style] * (1.0 - v(SPEED) * 0.01) * 0.2;
        if (! hard && held > 0.25) tau += v(HUMAN) * 0.003;
        shift = tau > 0 ? shift + (goal - shift) * (1.0 - std::exp (-dt / tau)) : goal;
        detected = near; target = juce::roundToInt (t); cents = (float) ((m - t) * 100.0);
    }

    void processBlock (juce::AudioBuffer<float>& buf, juce::MidiBuffer& midi) override {
        juce::ScopedNoDenormals nd;
        for (const auto meta : midi) {
            const auto msg = meta.getMessage();
            if (msg.isNoteOn()) keys[msg.getNoteNumber()] = true;
            if (msg.isNoteOff()) { const int k = msg.getNoteNumber(); keys[k] = false; if (pedal) sustained[k] = true; }
            if (msg.isControllerOfType (64)) { pedal = msg.getControllerValue() > 63; if (! pedal) std::fill (sustained, sustained + 128, false); }
            if (msg.isAllNotesOff()) { std::fill (keys, keys + 128, false); std::fill (sustained, sustained + 128, false); }
        }
        const int len = buf.getNumSamples(), ch = buf.getNumChannels();
        if (len == 0 || ch == 0) return;
        auto* L = buf.getWritePointer (0); auto* R = ch > 1 ? buf.getWritePointer (1) : nullptr;
        inLv = buf.getMagnitude (0, len);
        const bool on = v(ON) > 0.5f;
        const float formant = on ? std::pow (2.0f, v(FORM) * 0.004f) : 1.0f;
        for (int i = 0; i < len; ++i) {
            if (tuner.push (L[i], R ? R[i] : L[i])) analyse();
            float l, r;
            tuner.pull (on && voiced ? std::pow (2.0, juce::jlimit (-12.0, 12.0, shift) / 12.0) : 1.0, formant, l, r);
            L[i] = l; if (R) R[i] = r;
        }
        if (on) effects (buf);
        outLv = buf.getMagnitude (0, len);
    }

    void effects (juce::AudioBuffer<float>& buf) {
        const int len = buf.getNumSamples(), ch = juce::jmin (2, buf.getNumChannels());
        juce::dsp::AudioBlock<float> block (buf); juce::dsp::ProcessContextReplacing<float> ctx (block);
        if (v(EQ) > 0.5f)
            for (int c = 0; c < ch; ++c) {
                auto* x = buf.getWritePointer (c);
                for (int i = 0; i < len; ++i) x[i] += v(EQL) * (eq[c].processSingleSampleRaw (x[i]) - x[i]);
            }
        if (v(COMP) > 0.5f) { comp.setThreshold (-6.f - 30.f * v(COMPL)); comp.setRatio (4.f); comp.setAttack (5.f); comp.setRelease (100.f); comp.process (ctx); }
        if (v(CHO) > 0.5f) { chorus.setRate (0.8f); chorus.setDepth (0.25f); chorus.setCentreDelay (8.f); chorus.setFeedback (0.f); chorus.setMix (v(CHOL) * 0.6f); chorus.process (ctx); }
        const int size = (int) delay[0].size();
        for (int i = 0; i < len; ++i) {
            for (int c = 0; c < ch; ++c) {
                auto* x = buf.getWritePointer (c); auto& d = delay[c][(size_t) dpos];
                const float echo = d, send = v(DLY) > 0.5f ? x[i] : 0.f;
                d = send + echo * 0.35f;
                if (v(DLY) > 0.5f) x[i] += echo * v(DLYL) * 0.7f;
            }
            dpos = (dpos + 1) % size;
        }
        if (v(REV) > 0.5f) {
            juce::Reverb::Parameters r; r.roomSize = 0.6f; r.wetLevel = v(REVL) * 0.4f; r.dryLevel = 0.8f; reverb.setParameters (r);
            if (ch > 1) reverb.processStereo (buf.getWritePointer (0), buf.getWritePointer (1), len);
            else reverb.processMono (buf.getWritePointer (0), len);
        }
    }

    int getNumPrograms() override { return 20; }
    int getCurrentProgram() override { return program; }
    const juce::String getProgramName (int i) override { return juce::String (i + 1).paddedLeft ('0', 2) + ". " + PR[i].name; }
    void changeProgramName (int, const juce::String&) override {}
    void setCurrentProgram (int i) override {
        program = (i + 20) % 20; const auto& q = PR[program];
        const int vals[] = {q.speed, q.tol, q.trans, q.corr, q.form, q.vib, q.human, q.style};
        for (int k = 0; k < 8; ++k) set (k, (float) vals[k]);
        for (int k = 0; k < 5; ++k) set (EQ + k, (float) ((q.fx >> k) & 1));
    }
    std::unique_ptr<juce::XmlElement> xml() { auto t = state.copyState(); t.setProperty ("program", program, nullptr); return t.createXml(); }
    void load (const juce::XmlElement& x) {
        if (! x.hasTagName (state.state.getType())) return;
        auto t = juce::ValueTree::fromXml (x); program = juce::jlimit (0, 19, (int) t.getProperty ("program", 0)); state.replaceState (t);
    }
    void getStateInformation (juce::MemoryBlock& mb) override { if (auto x = xml()) copyXmlToBinary (*x, mb); }
    void setStateInformation (const void* d, int s) override { if (auto x = getXmlFromBinary (d, s)) load (*x); }
    const juce::String getName() const override { return "DragonAutoTune"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
};

struct Look : juce::LookAndFeel_V4 {
    Look() {
        setColour (juce::ComboBox::backgroundColourId, juce::Colour (0xff140608));
        setColour (juce::ComboBox::outlineColourId, juce::Colour (0xffd0101c));
        setColour (juce::PopupMenu::backgroundColourId, juce::Colour (0xff140608));
        setColour (juce::Slider::trackColourId, juce::Colour (0xffff2030));
        setColour (juce::Slider::thumbColourId, juce::Colour (0xffdddddd));
    }
    void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float t, float a0, float a1, juce::Slider&) override {
        auto r = juce::Rectangle<int> (x, y, w, h).toFloat().reduced (8);
        const auto c = r.getCentre(); const float a = a0 + t * (a1 - a0), rad = r.getWidth() / 2;
        g.setGradientFill ({juce::Colour (0xffeeeeee), c.x, r.getY(), juce::Colour (0xff55565c), c.x, r.getBottom(), false});
        g.fillEllipse (r.reduced (8));
        juce::Path arc; arc.addCentredArc (c.x, c.y, rad, rad, 0, a0, a, true);
        g.setColour (juce::Colour (0xffff2030)); g.strokePath (arc, juce::PathStrokeType (6));
        g.setColour (juce::Colours::black);
        g.drawLine ({c.getPointOnCircumference (rad * 0.25f, a), c.getPointOnCircumference (rad - 10, a)}, 4);
    }
};

using SA = juce::AudioProcessorValueTreeState::SliderAttachment;
struct Content : juce::Component, juce::Timer {
    Processor& proc; Look look;
    juce::Image bg = juce::ImageCache::getFromMemory (BinaryData::bg_png, BinaryData::bg_pngSize);
    juce::Slider knob[7], level[5]; std::unique_ptr<SA> ka[7], la[5];
    juce::ComboBox presets, style, key, scale;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> ca[3];
    juce::TextButton hit[11]; std::unique_ptr<juce::FileChooser> chooser;

    Content (Processor& pr) : proc (pr) {
        setLookAndFeel (&look);
        const int pos[7][3] = {{126,465,126},{320,465,126},{512,465,126},{1212,515,112},{1414,515,112},{1269,963,66},{87,897,80}};
        const int ids[7] = {SPEED, TOL, TRANS, CORR, FORM, VIB, HUMAN};
        for (int i = 0; i < 7; ++i) {
            knob[i].setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
            knob[i].setTextBoxStyle (juce::Slider::NoTextBox, true, 0, 0);
            knob[i].setBounds (juce::Rectangle<int> (pos[i][2], pos[i][2]).withCentre ({pos[i][0], pos[i][1]}));
            addAndMakeVisible (knob[i]); ka[i] = std::make_unique<SA> (proc.state, IDS[ids[i]], knob[i]);
        }
        const int fx[5] = {523, 635, 752, 869, 1006};
        for (int i = 0; i < 5; ++i) {
            level[i].setSliderStyle (juce::Slider::LinearHorizontal);
            level[i].setTextBoxStyle (juce::Slider::NoTextBox, true, 0, 0);
            level[i].setBounds (fx[i] - 50, 957, 100, 22);
            addAndMakeVisible (level[i]); la[i] = std::make_unique<SA> (proc.state, IDS[EQL + i], level[i]);
        }
        for (int i = 0; i < 20; ++i) presets.addItem (proc.getProgramName (i), i + 1);
        presets.setSelectedId (proc.program + 1, juce::dontSendNotification);
        presets.onChange = [this] { proc.setCurrentProgram (presets.getSelectedId() - 1); };
        presets.setBounds (1241, 323, 218, 36); addAndMakeVisible (presets);
        juce::ComboBox* boxes[3] = {&style, &key, &scale};
        const juce::Rectangle<int> rc[3] = {{177,872,226,36}, {1142,911,100,32}, {1142,867,182,37}};
        const int cid[3] = {STYLE, KEY, SCALE};
        for (int i = 0; i < 3; ++i) {
            boxes[i]->addItemList (dynamic_cast<juce::AudioParameterChoice*> (proc.state.getParameter (IDS[cid[i]]))->choices, 1);
            if (i == 2) for (int k = 0; k < SCALES.size(); ++k) boxes[i]->changeItemText (k + 1, juce::String::fromUTF8 (SCALES[k].toRawUTF8()));
            boxes[i]->setBounds (rc[i]); addAndMakeVisible (boxes[i]);
            ca[i] = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (proc.state, IDS[cid[i]], *boxes[i]);
        }
        const juce::Rectangle<int> h[11] = {{1203,322,36,38},{1461,322,36,38},{1204,368,92,33},{1308,368,89,33},{1410,368,86,33},
            {1265,621,188,44},{485,868,76,52},{597,868,76,52},{714,868,76,52},{831,868,76,52},{968,868,76,52}};
        for (int i = 0; i < 11; ++i) {
            hit[i].setBounds (h[i]); hit[i].setAlpha (0.0f); addAndMakeVisible (hit[i]);
            hit[i].onClick = [this, i] { press (i); };
        }
        setSize (1536, 1024); startTimerHz (30);
    }
    ~Content() override { setLookAndFeel (nullptr); }

    void press (int i) {
        if (i < 2) proc.setCurrentProgram (proc.program + (i == 0 ? -1 : 1));
        else if (i == 4) proc.setCurrentProgram (proc.program);
        else if (i == 5) proc.set (ON, proc.v (ON) > 0.5f ? 0.f : 1.f);
        else if (i >= 6) proc.set (EQ + i - 6, proc.v (EQ + i - 6) > 0.5f ? 0.f : 1.f);
        else {
            const bool save = i == 2;
            chooser = std::make_unique<juce::FileChooser> (save ? "Guardar preset" : "Cargar preset",
                juce::File::getSpecialLocation (juce::File::userDocumentsDirectory), "*.dragonpreset");
            chooser->launchAsync (juce::FileBrowserComponent::canSelectFiles
                | (save ? juce::FileBrowserComponent::saveMode : juce::FileBrowserComponent::openMode),
                [this, save] (const juce::FileChooser& fc) {
                    auto f = fc.getResult(); if (f == juce::File()) return;
                    if (save) { if (auto x = proc.xml()) x->writeTo (f.withFileExtension ("dragonpreset")); }
                    else if (auto x = juce::parseXML (f)) proc.load (*x);
                });
        }
    }
    void timerCallback() override { presets.setSelectedId (proc.program + 1, juce::dontSendNotification); repaint(); }

    static juce::Rectangle<int> keyRect (int note) {   // 4 octaves, note 0..47
        static const int white[12] = {0,0,1,1,2,3,3,4,4,5,5,6};
        const int n = note % 12, oct = note / 12, x = 30 + (int) ((oct * 7 + white[n]) * 52.7f);
        const bool black = n == 1 || n == 3 || n == 6 || n == 8 || n == 10;
        return black ? juce::Rectangle<int> (x + 36, 668, 32, 76) : juce::Rectangle<int> (x, 668, 52, 127);
    }
    static bool isBlack (int n) { return keyRect (n).getWidth() == 32; }
    void mouseDown (const juce::MouseEvent& e) override {
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < 48; ++i)
                if (isBlack (i) == (pass == 0) && keyRect (i).contains (e.getPosition())) {
                    if (e.mods.isRightButtonDown()) { proc.set (NOTES, 4095); proc.set (SCALE, 4); return; }
                    const int m = proc.mask() ^ (1 << (i % 12));
                    proc.set (NOTES, (float) m); proc.set (SCALE, 8); return;
                }
    }

    void text (juce::Graphics& g, const juce::String& s, juce::Rectangle<int> r, float size, bool cover = true) {
        if (cover) { g.setColour (juce::Colour (0xff100608)); g.fillRoundedRectangle (r.toFloat(), 8); }
        g.setColour (juce::Colours::white); g.setFont (juce::Font (juce::FontOptions (size, juce::Font::bold)));
        g.drawText (s, r, juce::Justification::centred);
    }
    void paint (juce::Graphics& g) override {
        g.drawImageAt (bg, 0, 0);
        const int mask = proc.mask(), det = proc.detected, tgt = proc.target;
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < 48; ++i) {
                if (isBlack (i) != (pass == 1)) continue;
                auto c = isBlack (i) ? juce::Colour (0xff101014) : juce::Colour (0xfff0e8e8);
                if (! ((mask >> (i % 12)) & 1)) c = juce::Colour (0xff6a6266);
                if (det >= 0 && i == det - 36) c = juce::Colours::orange;
                if (tgt >= 0 && i == tgt - 36) c = juce::Colour (0xffff2030);
                g.setColour (c); g.fillRect (keyRect (i).reduced (1));
            }
        g.setColour (juce::Colour (0xff100608)); g.fillEllipse (765, 460, 180, 160);
        const float cents = proc.cents;
        text (g, det >= 0 ? KEYS[det % 12] : "-", {790,470,130,75}, 70.f, false);
        text (g, juce::String (proc.hz.load(), 1) + " Hz", {780,545,150,22}, 18.f, false);
        text (g, "Objetivo " + (tgt >= 0 ? KEYS[tgt % 12] : juce::String ("-")) + "  " + juce::String (juce::roundToInt (cents)) + " c", {760,570,190,22}, 17.f, false);
        g.setColour (std::abs (cents) < 8 ? juce::Colours::lime : juce::Colour (0xffff2030));
        const float a = juce::jlimit (-50.f, 50.f, cents) * 0.025f;
        g.drawLine (855 + std::sin (a) * 95, 545 - std::cos (a) * 95, 855 + std::sin (a) * 125, 545 - std::cos (a) * 125, 7);
        for (int i = 0; i < 2; ++i) {
            const float db = juce::Decibels::gainToDecibels (i == 0 ? proc.inLv.load() : proc.outLv.load(), -48.f);
            const int ht = (int) (170 * juce::jlimit (0.f, 1.f, (db + 48.f) / 48.f));
            const int x = i == 0 ? 649 : 1061;
            g.setColour (juce::Colour (0xff100608)); g.fillRect (x, 448, 10, 172);
            g.setColour (juce::Colour (0xffff2030)); g.fillRect (x, 620 - ht, 10, ht);
        }
        text (g, juce::String (juce::roundToInt (proc.v (SPEED))), {70,557,114,36}, 22.f);
        text (g, juce::String (juce::roundToInt (proc.v (TOL))) + " Cents", {264,557,114,36}, 22.f);
        text (g, juce::String (juce::roundToInt (proc.v (TRANS))) + " ms", {460,557,116,36}, 22.f);
        text (g, juce::String (juce::roundToInt (proc.v (CORR))) + " %", {1158,579,110,37}, 22.f);
        text (g, juce::String (juce::roundToInt (proc.v (FORM))), {1359,577,112,34}, 20.f);
        text (g, proc.v (ON) > 0.5f ? "Afinar: ON" : "Afinar: OFF", {1272,626,172,34}, 20.f);
        text (g, "Humanizar", {40,931,100,26}, 17.f);
        text (g, "MIDI: nota = objetivo", {150,940,265,44}, 18.f);
        text (g, "Vibrato " + juce::String (juce::roundToInt (proc.v (VIB))) + " %", {1248,918,130,22}, 15.f);
        for (int i = 0; i < 5; ++i) {
            const bool on = proc.v (EQ + i) > 0.5f;
            g.setColour (on ? juce::Colour (0xffff2030) : juce::Colour (0xff333036));
            g.fillRoundedRectangle (hit[6 + i].getBounds().toFloat().reduced (8, 12), 14);
            g.setColour (juce::Colours::white);
            g.fillEllipse ((float) hit[6 + i].getX() + (on ? 42.f : 12.f), 882.f, 22.f, 22.f);
        }
    }
};

struct Editor : juce::AudioProcessorEditor {
    Content content;
    Editor (Processor& p) : AudioProcessorEditor (p), content (p) {
        addAndMakeVisible (content); setResizable (true, true); setResizeLimits (768, 512, 1536, 1024);
        getConstrainer()->setFixedAspectRatio (1.5); setSize (1152, 768);
    }
    void resized() override { content.setTransform (juce::AffineTransform::scale (getWidth() / 1536.0f)); }
};
juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
