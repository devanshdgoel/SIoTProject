/* pet_touch.h - self-capacitance touch on one ESP32 pin, and the gestures on it.
 *
 * No touch IC. The classic ESP32 has a capacitive sensing peripheral on ten of its
 * pins: it charges the pin, counts how long it takes to discharge through a known
 * path, and returns that count. A finger near the electrode adds perhaps a picofarad
 * to ground, the count falls, and that fall is the whole measurement. One wire from
 * GPIO27 to the conductive panel is the entire sensor.
 *
 * ---------------------------------------------------------------------------
 * Why a fixed threshold cannot work here
 *
 * The untouched count is not a constant. It drifts with supply voltage, with the
 * board warming up, with how much water is in the air, and with whatever the pet is
 * standing on. Across a day that drift is comfortably larger than the step a finger
 * makes, so a threshold chosen on the bench is wrong by the evening - it either
 * stops responding or it reports being stroked all night.
 *
 * This node happens to be measuring temperature and relative humidity, which are two
 * of the causes, so the irony is unusually direct.
 *
 * The fix is the standard one for any slowly-drifting baseline: track the untouched
 * level with a long exponential average and threshold the DEVIATION from it rather
 * than the raw value. The baseline is frozen while a touch is in progress, or it
 * would learn the finger and the touch would fade out under a steady hand - a long
 * press being exactly the gesture that must not do that. It is a high-pass filter on
 * the sensor, and the time constants below set where its corner sits: slow enough to
 * ignore a hand resting for a minute, fast enough to follow a warming room.
 *
 * ---------------------------------------------------------------------------
 * Gestures
 *
 *   TAP        a short contact, reported only once it is clear no second one follows
 *   DOUBLE_TAP two taps inside DOUBLE_GAP_MS
 *   PET        contact held past PET_MS, repeating while it is held
 *
 * A tap is deliberately delayed by DOUBLE_GAP_MS before it is reported. The first
 * half of a double tap is indistinguishable from a single one at the moment it
 * happens, so reporting immediately means every double tap also fires a single -
 * and here that would flip to the info screen and straight back out of it.
 */

#ifndef PET_TOUCH_H
#define PET_TOUCH_H

/* Which touch channel the pad is wired to. Override it in secrets.h to move the
 * electrode without editing this file.
 *
 * T7 (GPIO27) is the right choice and was never the problem. Of the ten channels,
 * T1/T2/T3/T5 are GPIO 0, 2, 15 and 12: all strapping pins that decide boot mode or
 * flash voltage, so a finger on one can stop the board booting. T8/T9 are GPIO
 * 32/33, which carry the external 32 kHz crystal on boards that populate it. T7 has
 * none of those problems and is clear of I2C on 21/22 and the PMS5003 on 25/26.
 *
 * Kept here because the channel spent an evening under suspicion for someone else's
 * fault: it gave 83%, 52%, 45%, 22% and then 2.5% for the same finger within a few
 * hours, which looked like a failing channel and was a loose electrode joint. It
 * now reads 43-85% consistently. Moving the pad was prepared and then abandoned;
 * measure the joint before blaming the silicon. */
#ifndef TOUCH_PIN
#define TOUCH_PIN T7            // GPIO27: a touch channel, not a strapping pin, and
#endif                          // clear of I2C on 21/22 and the PMS5003 on 25/26

/* A finger has to take this fraction off the baseline to count.
 *
 * It was 0.20, chosen for a finger on a foil panel. The electrode that actually got
 * built is the conductive housing, and measurement says that couples an order of
 * magnitude more weakly: a hand on the housing reads 7-11% where the same hand on
 * the bare pin reads 45-83%. At 0.20 every housing touch was logged and discarded,
 * which is why the face never moved.
 *
 * 0.06 is set from the noise, not from taste. The idle reading wanders within about
 * 0.5% of its baseline, and the worst single excursion observed across several
 * minutes of logging was 2.9%. Six percent clears that by rather more than two, and
 * TOUCH_CONFIRM then demands four consecutive samples, so a one-off spike cannot
 * latch a press - only a sustained drop can.
 *
 * This is a workaround for weak coupling, not a cure. Conductive filament and paint
 * are resistive, in the kilo- to megaohm range, and a resistive electrode damps the
 * measurement badly. A strip of aluminium or copper tape bonded to the inside face
 * of the housing and wired to the same pin would read 40-60% and let the threshold
 * go back up where noise cannot reach it. */
static const float    TOUCH_DROP      = 0.06f;
static const float    RELEASE_DROP    = 0.035f;  // hysteresis: let go lower than grab
/* Consecutive samples needed to call it a press.
 *
 * 2, not 4. The sample interval was MEASURED from the per-contact log, not assumed:
 * 58 samples over 2211 ms and 84 over 3205 ms both give 38 ms, because the poll
 * shares its loop with a 1024-byte display frame pushed at 100 kHz. Every comment
 * here claiming "~45 ms" or "~60 ms" was written against TOUCH_SAMPLE_MS = 15, a
 * rate this firmware has never actually run at.
 *
 * At 38 ms, demanding 4 samples means a finger must stay for 152 ms, and a brisk
 * tap does not. One was caught being thrown away: a 45% contact, utterly
 * unambiguous, lasting a single sample. Taps were unreliable by arithmetic.
 *
 * 2 samples is 76 ms, still two independent readings so a lone spike cannot latch,
 * and comfortably inside a real tap. The honest fix is to confirm by elapsed time
 * rather than sample count, so the meaning stops changing whenever loop speed does
 * - worth doing, but this is the one-line version that makes taps work now. */
static const uint8_t  TOUCH_CONFIRM   = 2;       // measured: 2 x 38 ms = ~76 ms
static const uint32_t TOUCH_SAMPLE_MS = 15;
static const uint32_t DOUBLE_GAP_MS   = 450;
static const uint32_t PET_MS          = 700;     // held this long is a stroke
static const uint32_t PET_REPEAT_MS   = 900;     // keep reporting while it continues
static const uint32_t BASELINE_TC_MS  = 20000;   // ~20 s to follow the room

enum TouchEvent { TOUCH_NONE, TOUCH_TAP, TOUCH_DOUBLE, TOUCH_PET };

static float    touchBase     = 0;
static bool     touchBaseInit = false;
static bool     touchHeld     = false;
static uint8_t  touchRun      = 0;
static uint32_t touchDownMs   = 0, touchUpMs = 0, lastPetMs = 0, lastSampleMs = 0;
static uint8_t  pendingTaps   = 0;
static uint32_t downGap       = 0;       // idle time before the current press
static uint16_t touchLastRaw  = 0;
static uint16_t touchMinRaw   = 0xFFFF;  // lowest reading since the last heartbeat

static void petTouchBegin() {
  // Seed the baseline from the pin as it is now. Whatever is touching it at boot
  // becomes "untouched", which is the only sane reference available - and the long
  // average corrects it within a minute if that assumption was wrong.
  uint32_t sum = 0;
  for (int i = 0; i < 16; i++) { sum += touchRead(TOUCH_PIN); delay(2); }
  touchBase = sum / 16.0f;
  touchBaseInit = touchBase > 0;
  Serial.printf("[touch] self-capacitance on T%d, baseline %.0f counts. Touch the "
                "pad now - you should see a line each time.\n",
                (int)TOUCH_PIN, touchBase);
  if (!touchBaseInit)
    Serial.println("[touch] baseline read as zero - the pin is probably shorted to ground");
}

/* Sample, track the baseline, and return at most one gesture per call. */
static TouchEvent petTouchPoll(uint32_t now) {
  if (!touchBaseInit) return TOUCH_NONE;
  if (now - lastSampleMs < TOUCH_SAMPLE_MS) {
    // Even with nothing to sample, a tap that has outlived the double-tap window is
    // now definitely single and can be released.
    if (pendingTaps == 1 && !touchHeld && now - touchUpMs > DOUBLE_GAP_MS) {
      pendingTaps = 0;
      return TOUCH_TAP;
    }
    return TOUCH_NONE;
  }
  lastSampleMs = now;

  uint16_t raw = touchRead(TOUCH_PIN);
  touchLastRaw = raw;
  if (raw && raw < touchMinRaw) touchMinRaw = raw;
  if (raw == 0) return TOUCH_NONE;                 // a failed conversion, not a touch

  float drop = (touchBase - raw) / touchBase;
  bool  near = drop > (touchHeld ? RELEASE_DROP : TOUCH_DROP);

  /* Say something whenever the pad notices ANYTHING.
   *
   * Without this the only two observable states are "a gesture fired" and
   * silence, and silence has far too many causes: a wire that fell off, an
   * electrode too small, a threshold too high for this panel, or - as actually
   * happened - an initialiser that was written and never called. Printing the raw
   * count beside the baseline separates them at a glance. No line at all while
   * you touch it means the electrode is not connected; a line whose drop never
   * reaches the threshold means TOUCH_DROP is too high. Rate-limited so a resting
   * hand cannot flood the log. */
  static uint32_t lastSay = 0;
  if (drop > TOUCH_DROP / 4.0f && now - lastSay > 1000) {
    lastSay = now;
    Serial.printf("[touch] raw %u  baseline %.0f  drop %.0f%%  (need %.0f%%)%s\n",
                  raw, touchBase, drop * 100.0f, TOUCH_DROP * 100.0f,
                  near ? "  <- registering" : "");
  }

  // The baseline only learns while nothing is on the pad, so a hand held still for
  // ten seconds stays a hand rather than becoming the new normal.
  if (!near) {
    float k = 1.0f - expf(-(float)TOUCH_SAMPLE_MS / BASELINE_TC_MS);
    touchBase += (raw - touchBase) * k;
  }

  if (near) {
    if (touchRun < TOUCH_CONFIRM) touchRun++;
    if (touchRun == TOUCH_CONFIRM && !touchHeld) {
      touchHeld = true;
      touchDownMs = now;
      lastPetMs = 0;
      // How long the pad was idle before this press. Captured here because a double
      // tap is two presses close together; measuring it at RELEASE instead would
      // charge the second tap's own duration against the same budget, so a gap of
      // 150 ms plus a press of 200 ms would spend 350 ms of DOUBLE_GAP_MS and a
      // comfortable double tap would arrive as two singles.
      downGap = now - touchUpMs;
    }
  } else {
    if (touchRun) touchRun--;
    if (touchRun == 0 && touchHeld) {
      touchHeld = false;
      touchUpMs = now;

      /* Anything that was not a stroke is a tap.
       *
       * This used to demand `held <= TAP_MAX_MS`, 400 ms, while a stroke needs
       * PET_MS, 700 ms. Between the two it emitted NOTHING: too slow to be a tap,
       * too brief to be a stroke, silently discarded. A deliberate press on a pad
       * sits in that 300 ms window more often than not, so the gesture the user
       * meant most clearly was the one most likely to be ignored - the pad logged
       * the contact and the face never moved.
       *
       * lastPetMs is zero unless a stroke already fired during THIS contact, which
       * is the single case where a release should stay silent. So it replaces the
       * duration test outright and no third constant is needed.
       *
       * The window test was also reading the wrong clock: touchDownMs had already
       * been overwritten by this tap's own press, so `now - touchDownMs` measured
       * how long the second tap lasted - under 400 ms by construction, therefore
       * always inside the window. The gap that matters is the idle time before
       * this press, which is captured as downGap at the press itself. */
      if (lastPetMs == 0) {
        if (pendingTaps == 1 && downGap < DOUBLE_GAP_MS) {
          pendingTaps = 0;
          return TOUCH_DOUBLE;
        }
        pendingTaps = 1;                           // held back until the window closes
      }
    }
  }

  /* One summary line per contact, printed when the pad is released.
   *
   * The rate-limited line above prints at most once a second, which is useless for
   * the question that actually matters: a 22% dip that fires no gesture is either a
   * press the state machine mishandled or a single-sample spike that was never a
   * press at all, and one line per second looks identical in both cases. Three
   * times tonight a deep drop produced silence and I guessed at the cause from that
   * line. This counts the samples instead.
   *
   * TOUCH_CONFIRM consecutive samples at TOUCH_SAMPLE_MS apart are needed to latch,
   * so a genuine three-second hold is ~200 samples and must report LATCHED. A
   * handful of samples over a few milliseconds is electrical - a charge injection
   * from a floating electrode, not a finger - and no threshold can rescue it. */
  {
    static uint16_t nearRun = 0, nearMin = 0xFFFF, runPeak = 0;
    static uint32_t nearFirst = 0;
    if (near) {
      if (nearRun == 0) { nearFirst = now; nearMin = 0xFFFF; runPeak = 0; }
      nearRun++;
      if (raw < nearMin) nearMin = raw;
      if (touchRun > runPeak) runPeak = touchRun;
    } else if (nearRun) {
      Serial.printf("[touch] contact: %u samples over %lu ms, min raw %u (%.1f%%), "
                    "confirm run peaked %u of %u -> %s\n",
                    nearRun, (unsigned long)(now - nearFirst), nearMin,
                    (touchBase - nearMin) / touchBase * 100.0f,
                    runPeak, (unsigned)TOUCH_CONFIRM,
                    runPeak >= TOUCH_CONFIRM ? "LATCHED" : "never latched");
      nearRun = 0;
    }
  }

  if (touchHeld && now - touchDownMs >= PET_MS && now - lastPetMs >= PET_REPEAT_MS) {
    lastPetMs = now;
    pendingTaps = 0;                               // a stroke is not two taps
    return TOUCH_PET;
  }
  if (pendingTaps == 1 && !touchHeld && now - touchUpMs > DOUBLE_GAP_MS) {
    pendingTaps = 0;
    return TOUCH_TAP;
  }
  return TOUCH_NONE;
}


/* ---------------------------------------------------------------- diagnostics
 *
 * Five boots in a row read the configured pad at 1995-2008 counts with no
 * deviation whatsoever, which is exactly what an UNCONNECTED pin looks like. But
 * that reading cannot tell two very different faults apart: a panel that is not
 * electrically bonded to this pin, and a panel bonded to a DIFFERENT pin. Both
 * leave the configured channel flat, and guessing between them costs a reflash
 * each time.
 *
 * Scanning all ten channels turns the guess into a measurement. Whichever one
 * moves when the panel is touched is the one the wire actually reaches, and the
 * line says so by name. If none of them moves, the metal is not connected to the
 * ESP32 at all and no choice of TOUCH_PIN will help.
 *
 * The heartbeat exists because silence had too many meanings. A line every five
 * seconds carrying the live count and the number a finger has to beat makes the
 * difference between "sampling, nothing touching it" and "not sampling" visible
 * without touching anything. Set TOUCH_DIAG to 0 once the panel is trusted. */
#ifndef TOUCH_DIAG
#define TOUCH_DIAG 1
#endif

#if TOUCH_DIAG
/* The all-channel scan that used to live here is gone, and this is why.
 *
 * It read every one of the ten touch channels every two seconds to find which pin
 * a wire actually reached. The idea was sound and the cost was not: the ESP32's
 * touch peripheral is one piece of shared hardware, and cycling it across ten
 * channels beside the pad's own reads disturbs them. The pad's resting count moved
 * from 1995-2008, measured over five boots, to about 2155 the moment the scan
 * appeared - and a finger on the bare pin, which had produced an unmistakable 83%
 * drop, stopped registering at all.
 *
 * So the diagnostic broke the thing it was diagnosing. Finding which pin the wire
 * reaches is worth doing, but not at the price of the channel that already works:
 * it belongs in a sketch of its own, run once, with the pad not running at all.
 *
 * The heartbeat below stays. It calls no hardware - it prints the values the poll
 * has already taken - so it cannot perturb anything, and it is what makes
 * "sampling, untouched" distinguishable from "not sampling". */
static const uint32_t HEARTBEAT_MS = 5000;
static uint32_t lastBeatMs        = 0;

static void petTouchBeat(uint32_t now) {
  if (now - lastBeatMs < HEARTBEAT_MS) return;
  lastBeatMs = now;
  /* The LOWEST reading of the last five seconds, not just the latest one.
   *
   * A threshold can only report what crosses it, and the question now is whether a
   * weak electrode couples AT ALL: 2% is a connected-but-resistive joint, 0% is no
   * joint. The rate-limited line above cannot answer that, because a contact
   * shorter than its own interval leaves no trace. A running minimum catches every
   * transient between beats, however brief, and needs no threshold to do it. */
  uint16_t lo = touchMinRaw == 0xFFFF ? touchLastRaw : touchMinRaw;
  float dip = touchBase > 0 ? (touchBase - lo) / touchBase * 100.0f : 0.0f;
  Serial.printf("[touch] idle: raw %u  baseline %.0f  lowest in 5s %u (%.1f%% dip)"
                "  on GPIO%d  - needs %.0f to register\n",
                touchLastRaw, touchBase, lo, dip, (int)TOUCH_PIN,
                touchBase * (1.0f - TOUCH_DROP));
  touchMinRaw = 0xFFFF;
}
#endif  // TOUCH_DIAG

#endif  // PET_TOUCH_H
