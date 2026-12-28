package com.cropdisease.detector;

import android.graphics.Color;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle state) {
        super.onCreate(state);
        bridge.getWebView().addJavascriptInterface(new Bars(), "Bars");
    }

    /** Lets the page colour the status and navigation bars when the farmer picks the dark or light screen. */
    private class Bars {
        @JavascriptInterface
        public void dark(boolean on) {
            runOnUiThread(() -> {
                int c = Color.parseColor(on ? "#0A130E" : "#EAF5DC");
                getWindow().setStatusBarColor(c);
                getWindow().setNavigationBarColor(c);
                WindowInsetsControllerCompat w = WindowCompat.getInsetsController(getWindow(), getWindow().getDecorView());
                w.setAppearanceLightStatusBars(!on);
                w.setAppearanceLightNavigationBars(!on);
            });
        }
    }
}
