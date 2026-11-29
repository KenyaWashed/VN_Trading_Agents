/**
 * MAVE-Q v7 In-Browser VN T+2.5 Bracket Order Backtester (< 50ms)
 * Mirrors `src/vn_rsi/v7_production/paper_broker.py` (`VirtualPaperBroker`) mathematically.
 * Research Topic / Virtual Paper-Trading Prototype (100% Virtual VND — No Financial Advice).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.V7BracketBacktester = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function roundHoseTick(price) {
    var px = Math.max(100.0, Number(price));
    var step = 100.0;
    if (px < 10000.0) step = 10.0;
    else if (px < 50000.0) step = 50.0;
    return Math.round(Math.round(px / step) * step * 100) / 100;
  }

  function oneWayCostBps(side, exchange, notionalVnd, adv20dVnd, rules) {
    var commBps = rules.commBps !== undefined ? Number(rules.commBps) : 15.0;
    var sellTaxBps = rules.sellTaxBps !== undefined ? Number(rules.sellTaxBps) : 10.0;
    var buyTaxBps = rules.buyTaxBps !== undefined ? Number(rules.buyTaxBps) : 0.0;
    var halfSpreads = { HOSE: 12.0, HNX: 25.0, UPCOM: 45.0 };
    var ex = String(exchange || "HOSE").toUpperCase();
    var halfSpread = halfSpreads[ex] !== undefined ? halfSpreads[ex] : 20.0;
    var impactCoeff = rules.impactCoeffBps !== undefined ? Number(rules.impactCoeffBps) : 35.0;
    var safeAdv = Math.max(1e6, Number(adv20dVnd || 1e9));
    var part = Math.min(Math.max(0.0, Number(notionalVnd)) / safeAdv, 1.0);
    var taxBps = side === "sell" ? sellTaxBps : buyTaxBps;
    return commBps + taxBps + halfSpread + impactCoeff * Math.sqrt(part);
  }

  function roundStdDev(arr) {
    if (arr.length < 2) return 0.0;
    var sum = 0.0;
    for (var i = 0; i < arr.length; i++) sum += arr[i];
    var mean = sum / arr.length;
    var sq = 0.0;
    for (var j = 0; j < arr.length; j++) {
      var d = arr[j] - mean;
      sq += d * d;
    }
    return Math.sqrt(sq / (arr.length - 1));
  }

  /**
   * Exact single- or multi-symbol ticket replay over bar snapshots (Parity-tested with VirtualPaperBroker).
   * @param {Array<Object>} tradingDays - Array of { date, barsBySymbol: { [sym]: DayBar }, pendingTickets: Array }
   * @param {Object} opts - { initialCapitalVnd, maxPositions, minHoldBars, commBps, sellTaxBps, enforceT25 }
   */
  function simulateTicketsSeries(tradingDays, opts) {
    opts = opts || {};
    var initialCap = Number(opts.initialCapitalVnd || 1000000000.0);
    var maxPositions = Math.max(1, Number(opts.maxPositions || 6));
    var intradaySameDay = Boolean(opts.intradaySameDay);
    var v8PyramidMode = Boolean(opts.v8PyramidMode);
    var enforceT25 = intradaySameDay ? false : (opts.enforceT25 !== undefined ? Boolean(opts.enforceT25) : true);
    var minHoldBars = enforceT25 ? Number(opts.minHoldBars !== undefined ? opts.minHoldBars : 3) : 1;
    var maxAdvPart = Number(opts.maxAdvParticipation !== undefined ? opts.maxAdvParticipation : 0.05);
    var rules = {
      commBps: opts.commBps !== undefined ? Number(opts.commBps) : 15.0,
      sellTaxBps: opts.sellTaxBps !== undefined ? Number(opts.sellTaxBps) : 10.0,
      buyTaxBps: 0.0,
      impactCoeffBps: opts.impactCoeffBps !== undefined ? Number(opts.impactCoeffBps) : 35.0
    };

    var cashVnd = initialCap;
    var realizedPnlVnd = 0.0;
    var peakNavVnd = initialCap;
    var maxDrawdown = 0.0;
    var positions = {}; // sym -> position obj
    var equityCurve = [];
    var tradeLog = [];
    var lossDayStreak = 0;
    var cooldownSessionsLeft = 0;
    var riskPctPerTrade = opts.riskPctPerTrade !== undefined ? Number(opts.riskPctPerTrade) : 0.0320;
    var eventCounts = {
      BUY_FILLED: 0,
      CANCELLED_FOMO_GAP: 0,
      CANCELLED_CEILING_LOCK: 0,
      CANCELLED_OUT_OF_ZONE: 0,
      GATE_REJECTED: 0,
      COOL_DOWN_SKIP: 0,
      TP1_PARTIAL: 0,
      TP2_PARTIAL: 0,
      TP2_FULL: 0,
      TP3_FULL: 0,
      BREAKEVEN_STOP: 0,
      PROFIT_LOCK_STOP: 0,
      EOD_SAME_DAY_CLOSE: 0,
      TRAILING_STOP: 0,
      SL_INTRADAY: 0,
      SL_HARD: 0,
      SL_GAP_DOWN: 0,
      LOCKED_T25: 0,
      FLOOR_TRAPPED: 0
    };

    function computeVnRiskShares(equityVnd, riskPct, entryPrice, stopLossPrice) {
      var riskBudget = Math.max(0.0, Number(equityVnd) * Number(riskPct));
      var priceRisk = Math.max(50.0, Number(entryPrice) - Number(stopLossPrice));
      var feePerShare = Number(entryPrice) * 0.0055;
      var unitLoss = priceRisk + feePerShare;
      var rawShares = Math.floor(riskBudget / Math.max(50.0, unitLoss));
      return Math.max(100, Math.floor(rawShares / 100) * 100);
    }

    function currentNav(barsToday) {
      var eq = 0.0;
      var syms = Object.keys(positions);
      for (var i = 0; i < syms.length; i++) {
        var sym = syms[i];
        var pos = positions[sym];
        var totSh = 0;
        var sumCost = 0.0;
        for (var k = 0; k < pos.lots.length; k++) {
          totSh += pos.lots[k].shares;
          sumCost += pos.lots[k].shares * pos.lots[k].entryPrice;
        }
        var avgE = totSh > 0 ? sumCost / totSh : 0.0;
        var px = barsToday[sym] ? barsToday[sym].close : avgE;
        eq += totSh * px;
      }
      return cashVnd + eq;
    }

    function sellAvailable(pos, sharesToSell, execPrice, barDate, bar, reason) {
      if (sharesToSell <= 0) return 0.0;
      var sold = 0;
      var costBasisSold = 0.0;
      var newLots = [];
      for (var i = 0; i < pos.lots.length; i++) {
        var lot = pos.lots[i];
        if (lot.status === "AVAILABLE_T25" && sold < sharesToSell) {
          var take = Math.min(lot.shares, sharesToSell - sold);
          sold += take;
          costBasisSold += take * lot.entryPrice;
          var rem = lot.shares - take;
          if (rem > 0) {
            lot.shares = rem;
            newLots.push(lot);
          }
        } else {
          newLots.push(lot);
        }
      }
      pos.lots = newLots;
      if (sold <= 0) return 0.0;

      var grossProceeds = sold * execPrice;
      var cBps = oneWayCostBps("sell", bar.exchange || "HOSE", grossProceeds, bar.adv20d || 1e9, rules);
      var feeVnd = grossProceeds * (cBps / 10000.0);
      var netProceeds = grossProceeds - feeVnd;
      var pnlVnd = netProceeds - costBasisSold;

      cashVnd += netProceeds;
      realizedPnlVnd += pnlVnd;
      eventCounts[reason] = (eventCounts[reason] || 0) + 1;
      tradeLog.push({
        date: barDate,
        symbol: pos.symbol,
        side: "SELL",
        reason: reason,
        shares: sold,
        price: Math.round(execPrice * 100) / 100,
        feeVnd: Math.round(feeVnd),
        pnlVnd: Math.round(pnlVnd),
        pnlPct: Math.round((pnlVnd / Math.max(1.0, costBasisSold)) * 10000) / 10000
      });
      return pnlVnd;
    }

    for (var dayIdx = 0; dayIdx < tradingDays.length; dayIdx++) {
      var day = tradingDays[dayIdx];
      var dStr = String(day.date);
      var barsToday = day.barsBySymbol || {};
      var pending = day.pendingTickets || [];

      if (intradaySameDay) {
        // v7.2 Same-Day Intraday Lifecycle (`Open -> TP1(1R)/TP2(2R)/TP3(3R)/SL -> EOD ATC Close`)
        var navStart = currentNav(barsToday);
        var dailyPnl = 0.0;
        var carrySyms = Object.keys(positions);
        for (var cIdx = 0; cIdx < carrySyms.length; cIdx++) {
          var cSym = carrySyms[cIdx];
          var cPos = positions[cSym];
          var cBar = barsToday[cSym];
          if (!cBar || cBar.isHalted) continue;
          var cFlrLock = Boolean(cBar.hitFloor) || (cBar.open <= cBar.floor * 1.001 && cBar.close <= cBar.floor * 1.001);
          if (cFlrLock) {
            eventCounts.FLOOR_TRAPPED += 1;
            continue;
          }
          var cTot = 0;
          for (var cl = 0; cl < cPos.lots.length; cl++) {
            cPos.lots[cl].status = "AVAILABLE_T25";
            cTot += cPos.lots[cl].shares;
          }
          dailyPnl += sellAvailable(cPos, cTot, cBar.open, dStr, cBar, "EOD_SAME_DAY_CLOSE");
          delete positions[cSym];
        }

        var inCooldown = cooldownSessionsLeft > 0;
        if (inCooldown) cooldownSessionsLeft -= 1;

        var todayFilled = 0;
        for (var itIdx = 0; itIdx < pending.length; itIdx++) {
          var itkt = pending[itIdx];
          if (itkt.action !== "BUY_BRACKET") continue;
          if (positions[itkt.symbol]) continue;
          var ib = barsToday[itkt.symbol];
          if (!ib || ib.isHalted) continue;
          if (ib.hitCeiling || ib.open >= ib.ceiling * 0.998) {
            eventCounts.CANCELLED_CEILING_LOCK += 1;
            continue;
          }
          if (ib.open > itkt.entryHigh) {
            eventCounts.CANCELLED_FOMO_GAP += 1;
            continue;
          }
          if (ib.open < itkt.entryLow) {
            eventCounts.CANCELLED_OUT_OF_ZONE += 1;
            continue;
          }
          if (!(ib.low <= itkt.entryHigh && ib.high >= itkt.entryLow)) {
            eventCounts.CANCELLED_OUT_OF_ZONE += 1;
            continue;
          }

          var iRawFill = Math.min(Math.max(ib.open, itkt.entryLow), itkt.entryHigh);
          iRawFill = Math.max(ib.low, Math.min(ib.high, iRawFill));
          var iFillPx = roundHoseTick(iRawFill);

          // 7-Gate Intraday Risk Check (`tradingbot` parity)
          var midE = 0.5 * (itkt.entryLow + itkt.entryHigh);
          var eWidth = midE > 0 ? (itkt.entryHigh - itkt.entryLow) / midE : 999.0;
          var slDistPct = midE > 0 ? (midE - itkt.stopLossPrice) / midE : -1.0;
          var slDistAbs = Math.max(50.0, iFillPx - itkt.stopLossPrice);
          var ceilRoom = ib.ceiling - iFillPx;
          if (inCooldown || lossDayStreak >= 3) {
            eventCounts.COOL_DOWN_SKIP += 1;
            continue;
          }
          if (
            eWidth < 0 || eWidth > 0.0480 ||
            slDistPct < 0.0055 || slDistPct > 0.0550 ||
            itkt.tp1Price <= itkt.entryHigh || itkt.tp1Price > ib.ceiling * 1.0001 ||
            dailyPnl <= -0.025 * (navStart + dailyPnl) ||
            (Object.keys(positions).length + todayFilled >= maxPositions) ||
            ceilRoom < 0.55 * slDistAbs
          ) {
            eventCounts.GATE_REJECTED += 1;
            continue;
          }

          var gateShares = computeVnRiskShares(navStart + dailyPnl, riskPctPerTrade, iFillPx, itkt.stopLossPrice);
          var iSlotsFree = Math.max(1, maxPositions - (Object.keys(positions).length + todayFilled));
          var iBudget = Math.min(cashVnd * 0.985, (navStart / maxPositions) * 1.15);
          iBudget = Math.min(iBudget, (cashVnd / iSlotsFree) * 1.25);
          var iMaxAdv = maxAdvPart * Math.max(ib.adv20d || 1e9, 1e8);
          var riskSizedVnd = gateShares * iFillPx;
          if ((itkt.positionSizeShares || 0) >= 100) {
            riskSizedVnd = Math.min(riskSizedVnd, Number(itkt.positionSizeShares) * iFillPx);
          }
          var iTargetNotional = Math.min(iBudget, iMaxAdv, riskSizedVnd);

          var iEstBps = oneWayCostBps("buy", ib.exchange || "HOSE", iTargetNotional, ib.adv20d || 1e9, rules);
          var iAfford = Math.min(iTargetNotional, cashVnd / (1.0 + iEstBps / 10000.0));
          var iShares = Math.floor(Math.max(0.0, iAfford) / iFillPx / 100) * 100;
          if (iShares < 100) continue;

          var iNotional = iShares * iFillPx;
          var iBuyBps = oneWayCostBps("buy", ib.exchange || "HOSE", iNotional, ib.adv20d || 1e9, rules);
          var iFeeBuy = iNotional * (iBuyBps / 10000.0);
          if (iNotional + iFeeBuy > cashVnd) continue;

          cashVnd -= (iNotional + iFeeBuy);
          dailyPnl -= iFeeBuy;
          todayFilled += 1;
          var tp1 = itkt.tp1Price;
          var tp2 = itkt.tp2Price;
          var tp3 = itkt.tp3Price && itkt.tp3Price > tp2 ? itkt.tp3Price : roundHoseTick(Math.min(ib.ceiling * 0.998, tp2 + Math.max(50.0, tp2 - tp1)));
          var iPos = {
            symbol: itkt.symbol,
            lots: [{ shares: iShares, buyDate: dStr, buyDayIdx: dayIdx, entryPrice: iFillPx, status: "AVAILABLE_T25" }],
            tp1Price: tp1,
            tp2Price: tp2,
            tp3Price: tp3,
            slPrice: itkt.stopLossPrice,
            tp1Hit: false,
            tp2Hit: false
          };
          positions[itkt.symbol] = iPos;
          eventCounts.BUY_FILLED += 1;
          tradeLog.push({
            date: dStr,
            symbol: itkt.symbol,
            side: "BUY",
            reason: "BUY_FILLED",
            shares: iShares,
            price: iFillPx,
            feeVnd: Math.round(iFeeBuy),
            pnlVnd: 0,
            pnlPct: 0.0
          });

          if (Boolean(ib.hitFloor) && ib.close <= ib.floor * 1.001) {
            eventCounts.FLOOR_TRAPPED += 1;
            continue;
          }

          var curSl = iPos.slPrice;
          var dnSwing = Math.max(0.0, iFillPx - ib.low);
          var upSwing = Math.max(0.0, ib.high - iFillPx);
          var slFirst = (ib.low <= curSl) && ((ib.close < iFillPx) || (dnSwing >= upSwing));

          function remShares(p) {
            var s = 0;
            for (var k = 0; k < p.lots.length; k++) s += p.lots[k].shares;
            return s;
          }

          if (slFirst) {
            dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, Math.min(iFillPx, curSl)), dStr, ib, "SL_INTRADAY");
          } else {
            if (ib.high >= tp1 && remShares(iPos) >= 100) {
              var half1 = Math.floor(remShares(iPos) / 2 / 100) * 100;
              var q1 = half1 >= 100 ? half1 : remShares(iPos);
              dailyPnl += sellAvailable(iPos, q1, Math.min(ib.ceiling, Math.max(iFillPx, tp1)), dStr, ib, "TP1_PARTIAL");
              iPos.tp1Hit = true;
              curSl = Math.max(curSl, roundHoseTick(iFillPx * 1.0025));
            }
            if (ib.high >= tp2 && remShares(iPos) >= 100) {
              var half2 = Math.floor(remShares(iPos) / 2 / 100) * 100;
              var q2 = half2 >= 100 ? half2 : remShares(iPos);
              var rTp2 = q2 < remShares(iPos) ? "TP2_PARTIAL" : "TP2_FULL";
              dailyPnl += sellAvailable(iPos, q2, Math.min(ib.ceiling, Math.max(tp1, tp2)), dStr, ib, rTp2);
              iPos.tp2Hit = true;
              curSl = Math.max(curSl, tp1);
            }
            if (ib.high >= tp3 && remShares(iPos) >= 100) {
              dailyPnl += sellAvailable(iPos, remShares(iPos), Math.min(ib.ceiling, Math.max(tp2, tp3)), dStr, ib, "TP3_FULL");
            }
            if (remShares(iPos) >= 100) {
              if (iPos.tp2Hit && ib.close <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, curSl), dStr, ib, "PROFIT_LOCK_STOP");
              } else if (iPos.tp1Hit && ib.close <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, curSl), dStr, ib, "BREAKEVEN_STOP");
              } else if (!iPos.tp1Hit && ib.low <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, Math.min(iFillPx, curSl)), dStr, ib, "SL_INTRADAY");
              } else {
                dailyPnl += sellAvailable(iPos, remShares(iPos), ib.close, dStr, ib, "EOD_SAME_DAY_CLOSE");
              }
            }
          }
          if (remShares(iPos) <= 0) delete positions[itkt.symbol];
        }

        if (todayFilled > 0) {
          if (dailyPnl < 0.0) {
            lossDayStreak += 1;
            if (lossDayStreak >= 3) {
              cooldownSessionsLeft = 1;
              lossDayStreak = 0;
            }
          } else if (dailyPnl > 0.0) {
            lossDayStreak = 0;
          }
        }

        var iEodNav = currentNav(barsToday);
        peakNavVnd = Math.max(peakNavVnd, iEodNav);
        var iDd = (iEodNav - peakNavVnd) / Math.max(1.0, peakNavVnd);
        maxDrawdown = Math.min(maxDrawdown, iDd);
        equityCurve.push({
          date: dStr,
          navVnd: Math.round(iEodNav),
          cashVnd: Math.round(cashVnd),
          drawdown: Math.round(iDd * 100000) / 100000
        });
        continue;
      }

      // 1. Advance T+2.5 settlement stages
      var openSyms = Object.keys(positions);
      for (var s0 = 0; s0 < openSyms.length; s0++) {
        var pos0 = positions[openSyms[s0]];
        for (var l0 = 0; l0 < pos0.lots.length; l0++) {
          var lot0 = pos0.lots[l0];
          var elapsed = dayIdx - lot0.buyDayIdx;
          if (!enforceT25 || elapsed >= minHoldBars) {
            lot0.status = "AVAILABLE_T25";
          } else if (elapsed === 2) {
            lot0.status = "PENDING_T2";
          } else if (elapsed === 1) {
            lot0.status = "PENDING_T1";
          } else {
            lot0.status = "PENDING_T0";
          }
        }
      }

      // 2. Exits
      for (var s1 = 0; s1 < openSyms.length; s1++) {
        var sym = openSyms[s1];
        var pos = positions[sym];
        var bar = barsToday[sym];
        if (!bar || bar.isHalted) continue;

        var avail = 0;
        var totSh = 0;
        var sumCost = 0.0;
        for (var l1 = 0; l1 < pos.lots.length; l1++) {
          totSh += pos.lots[l1].shares;
          sumCost += pos.lots[l1].shares * pos.lots[l1].entryPrice;
          if (pos.lots[l1].status === "AVAILABLE_T25") avail += pos.lots[l1].shares;
        }
        var avgEntry = totSh > 0 ? sumCost / totSh : 0.0;
        var isFloorLocked = Boolean(bar.hitFloor) || (bar.open <= bar.floor * 1.001 && bar.close <= bar.floor * 1.001);
        var slTouched = bar.open <= pos.slPrice || bar.low <= pos.slPrice;

        if (avail < 100) {
          if (slTouched) {
            eventCounts.LOCKED_T25 += 1;
          }
          continue;
        }
        if (isFloorLocked) {
          if (slTouched || pos.tp1Hit) {
            eventCounts.FLOOR_TRAPPED += 1;
          }
          continue;
        }

        if (v8PyramidMode) {
          var tp2WasHit = Boolean(pos.tp2Hit);
          var beLocked = pos.slPrice >= avgEntry * 1.008;
          function availRem(p) {
            var s = 0;
            for (var li = 0; li < p.lots.length; li++) {
              if (p.lots[li].status === "AVAILABLE_T25") s += p.lots[li].shares;
            }
            return s;
          }
          if (bar.open <= pos.slPrice) {
            var rsnOpen = pos.tp2Hit ? "PROFIT_LOCK_STOP" : (beLocked ? "BREAKEVEN_STOP" : "SL_GAP_DOWN");
            sellAvailable(pos, avail, bar.open, dStr, bar, rsnOpen);
          } else if (bar.low <= pos.slPrice) {
            var rsnLow = pos.tp2Hit ? "PROFIT_LOCK_STOP" : (beLocked ? "BREAKEVEN_STOP" : "SL_HARD");
            var slFillV8 = Math.max(bar.floor, Math.min(bar.high, pos.slPrice));
            sellAvailable(pos, avail, slFillV8, dStr, bar, rsnLow);
          } else if (tp2WasHit && pos.peakPrice > 0.0 && bar.low <= Math.max(pos.slPrice, roundHoseTick(pos.peakPrice * (1.0 - pos.trailingStopPct)))) {
            var trailPxV8 = Math.max(pos.slPrice, roundHoseTick(pos.peakPrice * (1.0 - pos.trailingStopPct)));
            var trailFillV8 = Math.max(bar.floor, bar.open < trailPxV8 ? Math.min(bar.open, trailPxV8) : trailPxV8);
            sellAvailable(pos, avail, trailFillV8, dStr, bar, "TRAILING_STOP");
          } else {
            if (!pos.tp1Hit && bar.high >= pos.tp1Price) {
              var q1V8 = avail >= 500
                ? Math.max(100, Math.floor((avail * 0.20) / 100) * 100)
                : (avail >= 400 ? Math.max(100, Math.floor((avail * 0.25) / 100) * 100) : Math.max(100, Math.floor(avail / 2 / 100) * 100));
              q1V8 = Math.min(q1V8, avail);
              var tp1FillV8 = Math.min(bar.ceiling, Math.max(bar.open, pos.tp1Price));
              sellAvailable(pos, q1V8, tp1FillV8, dStr, bar, "TP1_PARTIAL");
              pos.tp1Hit = true;
              pos.peakPrice = Math.max(pos.peakPrice || 0.0, bar.high);
            }
            var rem1 = availRem(pos);
            if (!pos.tp2Hit && pos.tp1Hit && rem1 >= 200 && bar.high >= pos.tp2Price) {
              var q2V8 = Math.min(rem1, Math.max(100, Math.floor((rem1 * 0.45) / 100) * 100));
              var tp2FillV8 = Math.min(bar.ceiling, Math.max(bar.open, pos.tp2Price));
              sellAvailable(pos, q2V8, tp2FillV8, dStr, bar, q2V8 < rem1 ? "TP2_PARTIAL" : "TP2_FULL");
              pos.tp2Hit = true;
              pos.slPrice = Math.max(pos.slPrice, roundHoseTick(avgEntry * 1.010), pos.tp1Price);
              pos.peakPrice = Math.max(pos.peakPrice || 0.0, bar.high);
            }
            var rem2 = availRem(pos);
            var tp3PxV8 = pos.tp3Price && pos.tp3Price > pos.tp2Price ? pos.tp3Price : pos.tp2Price * 1.08;
            if (rem2 >= 100 && bar.high >= tp3PxV8) {
              sellAvailable(pos, rem2, Math.min(bar.ceiling, Math.max(bar.open, tp3PxV8)), dStr, bar, "TP3_FULL");
            }
          }
        } else if (bar.open <= pos.slPrice) {
          sellAvailable(pos, avail, bar.open, dStr, bar, "SL_GAP_DOWN");
        } else if (bar.low <= pos.slPrice) {
          var slFill = Math.max(bar.floor, Math.min(bar.high, pos.slPrice));
          sellAvailable(pos, avail, slFill, dStr, bar, "SL_HARD");
        } else if (pos.tp1Hit && pos.peakPrice > 0.0 && bar.low <= pos.peakPrice * (1.0 - pos.trailingStopPct)) {
          var trailPx = pos.peakPrice * (1.0 - pos.trailingStopPct);
          var trailFill = Math.max(bar.floor, bar.open < trailPx ? Math.min(bar.open, trailPx) : trailPx);
          sellAvailable(pos, avail, trailFill, dStr, bar, "TRAILING_STOP");
        } else if (bar.high >= pos.tp2Price) {
          var tp2Fill = Math.min(bar.ceiling, Math.max(bar.open, pos.tp2Price));
          sellAvailable(pos, avail, tp2Fill, dStr, bar, "TP2_FULL");
        } else if (!pos.tp1Hit && bar.high >= pos.tp1Price) {
          var halfLots = Math.floor(avail / 2 / 100) * 100;
          var sellQty = halfLots >= 100 ? halfLots : avail;
          var tp1Fill = Math.min(bar.ceiling, Math.max(bar.open, pos.tp1Price));
          sellAvailable(pos, sellQty, tp1Fill, dStr, bar, "TP1_PARTIAL");
          pos.tp1Hit = true;
          pos.slPrice = Math.max(pos.slPrice, roundHoseTick(avgEntry * 1.002));
          pos.peakPrice = Math.max(pos.peakPrice, bar.high);
        }

        var remSh = 0;
        for (var l2 = 0; l2 < pos.lots.length; l2++) remSh += pos.lots[l2].shares;
        if (remSh <= 0) {
          delete positions[sym];
        } else if (pos.tp1Hit) {
          pos.peakPrice = Math.max(pos.peakPrice, bar.high);
        }
      }

      // 3. Entries from t-1 BUY_BRACKET tickets
      for (var tIdx = 0; tIdx < pending.length; tIdx++) {
        var tkt = pending[tIdx];
        if (tkt.action !== "BUY_BRACKET") continue;
        if (Object.keys(positions).length >= maxPositions) break;
        if (positions[tkt.symbol]) continue;
        var b = barsToday[tkt.symbol];
        if (!b || b.isHalted) continue;
        if (b.hitCeiling || b.open >= b.ceiling * 0.998) {
          eventCounts.CANCELLED_CEILING_LOCK += 1;
          continue;
        }
        if (b.open > tkt.entryHigh) {
          eventCounts.CANCELLED_FOMO_GAP += 1;
          continue;
        }
        if (!(b.low <= tkt.entryHigh && b.high >= tkt.entryLow)) {
          eventCounts.CANCELLED_OUT_OF_ZONE += 1;
          continue;
        }

        var rawFill = Math.min(Math.max(b.open, tkt.entryLow), tkt.entryHigh);
        rawFill = Math.max(b.low, Math.min(b.high, rawFill));
        var fillPx = roundHoseTick(rawFill);

        var slotsFree = Math.max(1, maxPositions - Object.keys(positions).length);
        var navNow = currentNav(barsToday);
        var budgetVnd = Math.min(cashVnd * 0.985, (navNow / maxPositions) * 1.05);
        budgetVnd = Math.min(budgetVnd, (cashVnd / slotsFree) * 1.35);
        var maxAdvVnd = maxAdvPart * Math.max(b.adv20d || 1e9, 1e8);
        var targetNotional = Math.min(budgetVnd, maxAdvVnd);
        if ((tkt.positionSizeShares || 0) >= 100) {
          targetNotional = Math.min(targetNotional, Number(tkt.positionSizeShares) * fillPx);
        }

        var estCostBps = oneWayCostBps("buy", b.exchange || "HOSE", targetNotional, b.adv20d || 1e9, rules);
        var affordable = Math.min(targetNotional, cashVnd / (1.0 + estCostBps / 10000.0));
        var shares = Math.floor(Math.max(0.0, affordable) / fillPx / 100) * 100;
        if (shares < 100) continue;

        var notional = shares * fillPx;
        var cBpsBuy = oneWayCostBps("buy", b.exchange || "HOSE", notional, b.adv20d || 1e9, rules);
        var feeBuy = notional * (cBpsBuy / 10000.0);
        var totalDebit = notional + feeBuy;
        if (totalDebit > cashVnd) continue;

        cashVnd -= totalDebit;
        positions[tkt.symbol] = {
          symbol: tkt.symbol,
          lots: [
            {
              shares: shares,
              buyDate: dStr,
              buyDayIdx: dayIdx,
              entryPrice: fillPx,
              status: enforceT25 ? "PENDING_T0" : "AVAILABLE_T25"
            }
          ],
          tp1Price: tkt.tp1Price,
          tp2Price: tkt.tp2Price,
          tp3Price: tkt.tp3Price || tkt.tp2Price,
          slPrice: tkt.stopLossPrice,
          trailingStopPct: tkt.trailingStopPct || 0.045,
          tp1Hit: false,
          tp2Hit: false,
          peakPrice: b.high
        };
        eventCounts.BUY_FILLED += 1;
        tradeLog.push({
          date: dStr,
          symbol: tkt.symbol,
          side: "BUY",
          reason: "BUY_FILLED",
          shares: shares,
          price: fillPx,
          feeVnd: Math.round(feeBuy),
          pnlVnd: 0,
          pnlPct: 0.0
        });
      }

      // 4. Mark-to-market EOD NAV
      var eodNav = currentNav(barsToday);
      peakNavVnd = Math.max(peakNavVnd, eodNav);
      var dd = (eodNav - peakNavVnd) / Math.max(1.0, peakNavVnd);
      maxDrawdown = Math.min(maxDrawdown, dd);
      equityCurve.push({
        date: dStr,
        navVnd: Math.round(eodNav),
        cashVnd: Math.round(cashVnd),
        drawdown: Math.round(dd * 100000) / 100000
      });
    }

    var finalNav = equityCurve.length > 0 ? equityCurve[equityCurve.length - 1].navVnd : cashVnd;
    var rets = [];
    for (var rIdx = 1; rIdx < equityCurve.length; rIdx++) {
      var prevN = Math.max(1.0, equityCurve[rIdx - 1].navVnd);
      rets.push((equityCurve[rIdx].navVnd - prevN) / prevN);
    }
    var meanRet = 0.0;
    for (var mIdx = 0; mIdx < rets.length; mIdx++) meanRet += rets[mIdx];
    meanRet = rets.length > 0 ? meanRet / rets.length : 0.0;
    var sdRet = roundStdDev(rets);
    var sharpe = sdRet > 1e-10 ? (meanRet / sdRet) * Math.sqrt(252.0) : 0.0;
    var totalRetPct = (finalNav / initialCap - 1.0) * 100.0;
    var sells = tradeLog.filter(function (t) {
      return t.side === "SELL";
    });
    var wins = sells.filter(function (t) {
      return t.pnlVnd > 0;
    }).length;

    return {
      finalNavVnd: Math.round(finalNav),
      cashVnd: Math.round(cashVnd),
      realizedPnlVnd: Math.round(realizedPnlVnd),
      totalReturnPct: Math.round(totalRetPct * 100) / 100,
      netSharpe: Math.round(sharpe * 1000) / 1000,
      maxDrawdownPct: Math.round(maxDrawdown * 10000) / 100,
      winRatePct: sells.length > 0 ? Math.round((wins / sells.length) * 10000) / 100 : 0.0,
      tradesClosed: sells.length,
      eventCounts: eventCounts,
      equityCurve: equityCurve,
      tradeLog: tradeLog
    };
  }

  /**
   * MAVE-Q v8.0 In-Browser Backtest Lab Runner (< 50ms).
   * Supports BOTH Full 30-Stock Neural Portfolio (`MAVE-Q_v8_PORTFOLIO`) AND Individual Stock (`FPT`, etc.)
   * with strictly causal regime gating & Asymmetric 25%/35%/40% Fee-Covered Breakeven Pyramid.
   */
  function runBacktest(symbol, candles, params) {
    params = params || {};
    var t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    var startDate = params.startDate || "2019-01-01";
    var endDate = params.endDate || "2099-12-31";
    var entryLowPct = Number(params.entryLowPct !== undefined ? params.entryLowPct : 0.015);
    var entryHighPct = Number(params.entryHighPct !== undefined ? params.entryHighPct : 0.008);
    var tp1Pct = Number(params.tp1Pct !== undefined ? params.tp1Pct : 0.034);
    var tp2Pct = Number(params.tp2Pct !== undefined ? params.tp2Pct : 0.140);
    var slPct = Number(params.slPct !== undefined ? params.slPct : 0.105);
    var intradaySameDay = params.intradaySameDay !== undefined ? Boolean(params.intradaySameDay) : false;
    var enforceT25 = intradaySameDay ? false : (params.enforceT25 !== undefined ? Boolean(params.enforceT25) : true);

    // Mode A: Full 30-Stock MAVE-Q v7.3 Portfolio Backtest (< 35ms)
    if ((symbol === "MAVE-Q_v73_PORTFOLIO" || symbol === "MAVE-Q_v8_PORTFOLIO") && params.allCandlesBySymbol) {
      var allMap = params.allCandlesBySymbol;
      var symsList = Object.keys(allMap).filter(function (s) { return s !== "VNINDEX"; }).sort();
      var dateSet = {};
      var idxBySymDate = {};
      for (var sIdx = 0; sIdx < symsList.length; sIdx++) {
        var symK = symsList[sIdx];
        var arrC = allMap[symK] || [];
        idxBySymDate[symK] = {};
        for (var ci = 0; ci < arrC.length; ci++) {
          var tm = arrC[ci].time;
          if (tm >= startDate && tm <= endDate) dateSet[tm] = true;
          idxBySymDate[symK][tm] = ci;
        }
      }
      var allDates = Object.keys(dateSet).sort();
      if (allDates.length < 25) {
        return {
          error: "Insufficient portfolio dates",
          elapsedMs: 0,
          finalNavVnd: Number(params.initialCapitalVnd || 1000000000),
          totalReturnPct: 0,
          netSharpe: 0,
          maxDrawdownPct: 0,
          winRatePct: 0,
          tradesClosed: 0,
          eventCounts: {},
          equityCurve: [],
          tradeLog: []
        };
      }

      var sigByDate = {};
      var v8Sigs = params.v8Signals || [];
      for (var sgI = 0; sgI < v8Sigs.length; sgI++) {
        sigByDate[v8Sigs[sgI].date] = v8Sigs[sgI];
      }

      var portDays = [];
      var prevPortPending = [];
      var runSum20 = {};
      for (var rsI = 0; rsI < symsList.length; rsI++) runSum20[symsList[rsI]] = 0.0;

      for (var dI = 0; dI < allDates.length; dI++) {
        var dtStr = allDates[dI];
        var barsToday = {};
        var aboveMa20 = 0;
        var validCnt = 0;
        var mktR5Sum = 0.0;
        var mktR20Sum = 0.0;

        for (var kS = 0; kS < symsList.length; kS++) {
          var sk = symsList[kS];
          var cArr = allMap[sk];
          var posIdx = idxBySymDate[sk][dtStr];
          if (posIdx === undefined) continue;
          var cb = cArr[posIdx];
          barsToday[sk] = {
            symbol: sk,
            exchange: "HOSE",
            open: cb.open,
            high: cb.high,
            low: cb.low,
            close: cb.close,
            ceiling: cb.ceiling || roundHoseTick(cb.close * 1.07),
            floor: cb.floor || roundHoseTick(cb.close * 0.93),
            adv20d: Math.max(2e9, cb.close * Math.max(10000, cb.volume || 500000)),
            hitCeiling: cb.ceiling ? cb.close >= cb.ceiling * 0.998 : false,
            hitFloor: cb.floor ? cb.close <= cb.floor * 1.002 : false,
            isHalted: false
          };
          if (intradaySameDay) {
            runSum20[sk] += cb.close;
            if (posIdx >= 20) {
              runSum20[sk] -= cArr[posIdx - 20].close;
              if (cb.close > runSum20[sk] / 20.0) aboveMa20 += 1;
              mktR5Sum += cb.close / Math.max(1.0, cArr[posIdx - 5].close) - 1.0;
              mktR20Sum += cb.close / Math.max(1.0, cArr[posIdx - 20].close) - 1.0;
              validCnt += 1;
            }
          }
        }

        portDays.push({ date: dtStr, barsBySymbol: barsToday, pendingTickets: prevPortPending });
        prevPortPending = [];

        if (intradaySameDay) {
          var breadth = validCnt > 0 ? aboveMa20 / validCnt : 0.0;
          var mkt5 = validCnt > 0 ? mktR5Sum / validCnt : 0.0;
          var mkt20 = validCnt > 0 ? mktR20Sum / validCnt : 0.0;
          if (breadth >= 0.35 && mkt20 >= -0.04 && mkt5 >= -0.028) {
            var intraCands = [];
            for (var uS = 0; uS < symsList.length; uS++) {
              var symU = symsList[uS];
              var arrU = allMap[symU];
              var ixU = idxBySymDate[symU][dtStr];
              if (ixU === undefined || ixU < 60) continue;
              var curU = arrU[ixU];
              var r1U = curU.close / Math.max(1.0, arrU[ixU - 1].close) - 1.0;
              var r5U = curU.close / Math.max(1.0, arrU[ixU - 5].close) - 1.0;
              var r20U = curU.close / Math.max(1.0, arrU[ixU - 20].close) - 1.0;
              var r60U = curU.close / Math.max(1.0, arrU[ixU - 60].close) - 1.0;
              var ibsU = (curU.close - curU.low) / Math.max(1.0, curU.high - curU.low);
              if (r1U <= -0.025 && r5U >= -0.075 && ibsU <= 0.22 && r20U >= -0.02) {
                intraCands.push({ sym: symU, sc: 10.0 - r1U * 30.0, close: curU.close, hi: 0.014, lo: 0.050 });
              } else if (r20U >= 0.025 && r60U >= 0.03 && r5U >= -0.035) {
                intraCands.push({ sym: symU, sc: 2.0 + r20U * 10.0 + r60U * 5.0, close: curU.close, hi: 0.030, lo: 0.050 });
              }
            }
            intraCands.sort(function (a, b) { return b.sc - a.sc; });
            for (var icI = 0; icI < Math.min(3, intraCands.length); icI++) {
              var ic = intraCands[icI];
              var nFlr = roundHoseTick(ic.close * 0.93);
              var nCeil = roundHoseTick(ic.close * 1.07);
              var eHiI = roundHoseTick(ic.close * (1.0 - ic.hi));
              var eLoI = roundHoseTick(Math.max(nFlr * 1.015, ic.close * (1.0 - ic.lo)));
              var midI = 0.5 * (eLoI + eHiI);
              var slI = roundHoseTick(Math.max(nFlr, midI * 0.952));
              var rDistI = Math.max(50.0, midI - slI);
              var tp1I = Math.min(roundHoseTick(nCeil * 0.996), roundHoseTick(midI + 0.80 * rDistI));
              var tp2I = Math.min(roundHoseTick(nCeil * 0.997), roundHoseTick(midI + 1.45 * rDistI));
              var tp3I = Math.min(roundHoseTick(nCeil * 0.998), roundHoseTick(midI + 2.10 * rDistI));
              prevPortPending.push({
                symbol: ic.sym,
                action: "BUY_BRACKET",
                entryLow: eLoI,
                entryHigh: eHiI,
                tp1Price: tp1I,
                tp2Price: tp2I,
                tp3Price: tp3I,
                stopLossPrice: slI,
                trailingStopPct: 0.014,
                positionSizeShares: 90000
              });
            }
          }
        } else if (sigByDate[dtStr]) {
          var initCapP = Number(params.initialCapitalVnd || 1000000000.0);
          var candsV8 = (sigByDate[dtStr].cands || []).filter(function (x) { return Number(x.alpha || 0) >= 0.55; });
          for (var cV = 0; cV < Math.min(4, candsV8.length); cV++) {
            var cd = candsV8[cV];
            var atrC = cd.atr || 0.024;
            var eLoP = roundHoseTick(cd.close * (1.0 - Math.max(0.003, entryLowPct)));
            var eHiP = roundHoseTick(cd.close * (1.0 + Math.max(0.002, entryHighPct)));
            var midP = 0.5 * (eLoP + eHiP);
            var tp1P = roundHoseTick(Math.max(eHiP * 1.018, midP * (1.0 + tp1Pct)));
            var tp2P = roundHoseTick(Math.max(tp1P * 1.055, cd.close * (1.0 + Math.max(tp2Pct, 6.0 * atrC))));
            var tp3P = roundHoseTick(Math.max(tp2P * 1.060, cd.close * (1.0 + Math.max(tp2Pct * 1.85, 12.0 * atrC))));
            var slP = roundHoseTick(Math.min(eLoP * 0.985, cd.close * (1.0 - slPct)));
            var invVolP = Math.min(1.25, Math.max(0.70, 0.025 / atrC));
            var shP = Math.max(100, Math.floor(((initCapP / 4.0) * invVolP) / Math.max(1000.0, eHiP) / 100) * 100);
            prevPortPending.push({
              symbol: cd.sym,
              action: "BUY_BRACKET",
              entryLow: eLoP,
              entryHigh: eHiP,
              tp1Price: tp1P,
              tp2Price: tp2P,
              tp3Price: tp3P,
              stopLossPrice: slP,
              trailingStopPct: Math.min(0.135, Math.max(0.075, 4.8 * atrC)),
              positionSizeShares: shP
            });
          }
        }
      }

      var pRes = simulateTicketsSeries(portDays, {
        initialCapitalVnd: Number(params.initialCapitalVnd || 1000000000.0),
        maxPositions: intradaySameDay ? 3 : 4,
        commBps: Number(params.commBps !== undefined ? params.commBps : 15.0),
        sellTaxBps: Number(params.sellTaxBps !== undefined ? params.sellTaxBps : 10.0),
        intradaySameDay: intradaySameDay,
        v8PyramidMode: !intradaySameDay,
        enforceT25: enforceT25,
        riskPctPerTrade: intradaySameDay ? 0.045 : 0.032,
        maxAdvParticipation: 0.15
      });
      var t1P = typeof performance !== "undefined" ? performance.now() : Date.now();
      pRes.elapsedMs = Math.round((t1P - t0) * 100) / 100;
      return pRes;
    }

    // Mode B: Individual Stock v8.0 Causal Regime-Gated Relative-Strength Pyramid (< 15ms)
    var filtered = candles.filter(function (c) {
      return c.time >= startDate && c.time <= endDate;
    });
    if (filtered.length < 25) {
      return {
        error: "Insufficient candles in selected range",
        elapsedMs: 0,
        finalNavVnd: Number(params.initialCapitalVnd || 1000000000),
        totalReturnPct: 0,
        netSharpe: 0,
        maxDrawdownPct: 0,
        winRatePct: 0,
        tradesClosed: 0,
        eventCounts: {},
        equityCurve: [],
        tradeLog: []
      };
    }

    // Precompute causal VNINDEX benchmark regime map if provided
    var bmMap = null;
    if (params.benchmarkCandles && params.benchmarkCandles.length >= 65) {
      bmMap = {};
      var bcs = params.benchmarkCandles;
      var bSum50 = 0.0;
      for (var bi = 0; bi < bcs.length; bi++) {
        bSum50 += bcs[bi].close;
        if (bi >= 50) bSum50 -= bcs[bi - 50].close;
        var bMa50 = bSum50 / Math.min(50, bi + 1);
        var bR20 = bi >= 20 ? bcs[bi].close / Math.max(1.0, bcs[bi - 20].close) - 1.0 : 0.0;
        var bR60 = bi >= 60 ? bcs[bi].close / Math.max(1.0, bcs[bi - 60].close) - 1.0 : 0.0;
        bmMap[bcs[bi].time] = {
          bull: bcs[bi].close > bMa50 * 1.002 && bR20 > -0.005,
          r20: bR20,
          r60: bR60
        };
      }
    }

    var tradingDays = [];
    var prevPending = [];
    var sum20Close = 0.0;
    var sum50Close = 0.0;
    var sum20Val = 0.0;
    var ma50Hist = [];

    for (var i = 0; i < filtered.length; i++) {
      var c = filtered[i];
      sum20Close += c.close;
      sum50Close += c.close;
      sum20Val += c.close * Math.max(1000, c.volume || 500000);
      if (i >= 20) {
        sum20Close -= filtered[i - 20].close;
        sum20Val -= filtered[i - 20].volume ? filtered[i - 20].close * Math.max(1000, filtered[i - 20].volume) : filtered[i - 20].close * 500000;
      }
      if (i >= 50) {
        sum50Close -= filtered[i - 50].close;
      }
      var ma20 = sum20Close / Math.min(20, i + 1);
      var ma50 = sum50Close / Math.min(50, i + 1);
      ma50Hist.push(ma50);
      var adv20d = Math.max(2e9, sum20Val / Math.min(20, i + 1));

      var barsMap = {};
      barsMap[symbol] = {
        symbol: symbol,
        exchange: "HOSE",
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
        ceiling: c.ceiling || roundHoseTick(c.close * 1.07),
        floor: c.floor || roundHoseTick(c.close * 0.93),
        adv20d: adv20d,
        hitCeiling: c.ceiling ? c.close >= c.ceiling * 0.998 : false,
        hitFloor: c.floor ? c.close <= c.floor * 1.002 : false,
        isHalted: false
      };

      tradingDays.push({
        date: c.time,
        barsBySymbol: barsMap,
        pendingTickets: prevPending
      });

      prevPending = [];
      if (intradaySameDay && i >= 60) {
        var r1I = c.close / Math.max(1.0, filtered[i - 1].close) - 1.0;
        var r5I = c.close / Math.max(1.0, filtered[i - 5].close) - 1.0;
        var r20I = c.close / Math.max(1.0, filtered[i - 20].close) - 1.0;
        var ibI = (c.close - c.low) / Math.max(1.0, c.high - c.low);
        var bmOkI = bmMap ? (bmMap[c.time] ? bmMap[c.time].bull : false) : (c.close > ma50);
        if (bmOkI && ((r1I <= -0.022 && ibI <= 0.25 && r20I >= -0.02) || (c.close > ma50 && r20I >= 0.025 && r5I >= -0.03))) {
          var nFlrS = roundHoseTick(c.close * 0.93);
          var nCeilS = roundHoseTick(c.close * 1.07);
          var eHiS = roundHoseTick(c.close * (r1I <= -0.022 ? 0.988 : 0.974));
          var eLoS = roundHoseTick(Math.max(nFlrS * 1.015, c.close * 0.952));
          var midS = 0.5 * (eLoS + eHiS);
          var slS = roundHoseTick(Math.max(nFlrS, midS * 0.954));
          var rDistS = Math.max(50.0, midS - slS);
          prevPending.push({
            symbol: symbol,
            action: "BUY_BRACKET",
            entryLow: eLoS,
            entryHigh: eHiS,
            tp1Price: Math.min(roundHoseTick(nCeilS * 0.996), roundHoseTick(midS + 0.85 * rDistS)),
            tp2Price: Math.min(roundHoseTick(nCeilS * 0.997), roundHoseTick(midS + 1.55 * rDistS)),
            tp3Price: Math.min(roundHoseTick(nCeilS * 0.998), roundHoseTick(midS + 2.20 * rDistS)),
            stopLossPrice: slS,
            trailingStopPct: 0.014,
            positionSizeShares: 0
          });
        }
      } else if (!intradaySameDay && i >= 65) {
        var ma50Prev15 = ma50Hist[i - 15];
        var ret3 = c.close / Math.max(1.0, filtered[i - 3].close) - 1.0;
        var ret20 = c.close / Math.max(1.0, filtered[i - 20].close) - 1.0;
        var ret60 = c.close / Math.max(1.0, filtered[i - 60].close) - 1.0;
        var bmRec = bmMap ? bmMap[c.time] : null;
        var mktBull = bmRec ? bmRec.bull : (c.close >= ma50 && ma20 >= ma50);
        var reqR20 = bmRec ? Math.max(0.015, bmRec.r20 - 0.01) : 0.015;
        var reqR60 = bmRec ? Math.max(0.040, bmRec.r60) : 0.040;

        if (
          mktBull &&
          c.close > ma50 * 1.01 &&
          ma20 > ma50 &&
          ma50 > ma50Prev15 * 1.01 &&
          ret20 >= reqR20 &&
          ret60 >= reqR60 &&
          ret3 >= -0.040 &&
          ret3 <= 0.005
        ) {
          var eLow = roundHoseTick(c.close * (1.0 - Math.max(0.010, entryLowPct)));
          var eHigh = roundHoseTick(c.close * (1.0 + Math.min(0.006, entryHighPct)));
          var tp1 = roundHoseTick(c.close * (1.0 + tp1Pct));
          var tp2 = roundHoseTick(Math.max(tp1 * 1.06, c.close * (1.0 + tp2Pct)));
          var tp3 = roundHoseTick(Math.max(tp2 * 1.08, c.close * (1.0 + Math.max(tp2Pct * 1.8, 0.24))));
          var sl = roundHoseTick(c.close * (1.0 - slPct));
          prevPending.push({
            symbol: symbol,
            action: "BUY_BRACKET",
            entryLow: eLow,
            entryHigh: eHigh,
            tp1Price: tp1,
            tp2Price: tp2,
            tp3Price: tp3,
            stopLossPrice: sl,
            trailingStopPct: 0.075,
            positionSizeShares: 0
          });
        }
      }
    }

    var res = simulateTicketsSeries(tradingDays, {
      initialCapitalVnd: Number(params.initialCapitalVnd || 1000000000.0),
      maxPositions: 1,
      commBps: Number(params.commBps !== undefined ? params.commBps : 15.0),
      sellTaxBps: Number(params.sellTaxBps !== undefined ? params.sellTaxBps : 10.0),
      intradaySameDay: intradaySameDay,
      v8PyramidMode: !intradaySameDay,
      enforceT25: enforceT25,
      riskPctPerTrade: 0.042,
      maxAdvParticipation: 0.20
    });
    var t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
    res.elapsedMs = Math.round((t1 - t0) * 100) / 100;
    return res;
  }

  return {
    roundHoseTick: roundHoseTick,
    oneWayCostBps: oneWayCostBps,
    simulateTicketsSeries: simulateTicketsSeries,
    runBacktest: runBacktest
  };
});
