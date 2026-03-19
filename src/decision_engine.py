"""
Decision Engine Module
Rule-based system to recommend actions and timing
"""

import pandas as pd
import numpy as np
from config import (
    ENERGY_LOW_THRESHOLD, ENERGY_HIGH_THRESHOLD,
    STRESS_LOW_THRESHOLD, STRESS_HIGH_THRESHOLD
)


class DecisionEngine:
    """
    Intelligent rule-based system that recommends:
    - what_to_do: action recommendation
    - when_to_do: timing recommendation

    Based on:
    - predicted_state
    - predicted_intensity
    - stress_level
    - energy_level
    - time_of_day
    """

    def __init__(self):
        """Initialize decision engine with activity recommendations"""

        # Define activity categories
        self.activities = {
            'breathing_exercise': 'Practice deep breathing or box breathing',
            'short_walk': 'Take a 5-10 minute walk',
            'rest': 'Take a rest or short nap',
            'meditation': 'Try a guided meditation',
            'journaling': 'Write in your journal to process thoughts',
            'deep_work': 'Focus on deep, meaningful work',
            'light_tasks': 'Work on light, easy tasks',
            'creative_work': 'Engage in creative activities',
            'social_connection': 'Connect with someone',
            'physical_activity': 'Do some exercise or stretching',
            'break': 'Take a complete break',
            'planning': 'Organize and plan your day',
            'review': 'Review and reflect on your progress',
            'nothing_urgent': 'Continue with your current activities'
        }

    def decide(self, predicted_state, predicted_intensity, stress_level,
               energy_level, time_of_day, original_stress=None, original_energy=None):
        """
        Make decision based on all inputs

        Args:
            predicted_state: Predicted emotional state (string)
            predicted_intensity: Predicted intensity (1-5)
            stress_level: Current stress level (normalized or original)
            energy_level: Current energy level (normalized or original)
            time_of_day: Time of day (string)
            original_stress: Original stress level before normalization (optional)
            original_energy: Original energy level before normalization (optional)

        Returns:
            Tuple of (what_to_do, when_to_do)
        """
        # Use original values if available, otherwise use provided values
        stress = original_stress if original_stress is not None else stress_level
        energy = original_energy if original_energy is not None else energy_level

        # Determine when to do the activity
        when_to_do = self._determine_timing(time_of_day, energy, stress)

        # Determine what to do based on state and context
        what_to_do = self._determine_activity(
            predicted_state, predicted_intensity, stress, energy, time_of_day
        )

        return what_to_do, when_to_do

    def _determine_timing(self, time_of_day, energy, stress):
        """
        Determine optimal timing for activities
        """
        # Night time - avoid heavy activities
        if time_of_day == 'night':
            if stress > STRESS_HIGH_THRESHOLD:
                return 'now_before_sleep'
            else:
                return 'tonight_or_tomorrow_morning'

        # Morning - good for planning and deep work
        if time_of_day in ['morning', 'early_morning']:
            if energy > ENERGY_HIGH_THRESHOLD:
                return 'now_while_fresh'
            else:
                return 'after_coffee_or_breakfast'

        # Afternoon
        if time_of_day == 'afternoon':
            if energy < ENERGY_LOW_THRESHOLD:
                return 'after_a_short_break'
            else:
                return 'now'

        # Evening
        if time_of_day == 'evening':
            if energy < ENERGY_LOW_THRESHOLD or stress > STRESS_HIGH_THRESHOLD:
                return 'tomorrow_morning'
            else:
                return 'tonight_if_you_have_energy'

        return 'when_ready'

    def _determine_activity(self, state, intensity, stress, energy, time_of_day):
        """
        Determine recommended activity based on emotional state and context
        """
        # HIGH STRESS + LOW ENERGY = Need immediate relief
        if stress > STRESS_HIGH_THRESHOLD and energy < ENERGY_LOW_THRESHOLD:
            return 'breathing_exercise'

        # OVERWHELMED state - need to decompress
        if state == 'overwhelmed':
            if intensity >= 4:
                if time_of_day == 'night':
                    return 'rest'
                else:
                    return 'short_walk'
            else:
                return 'journaling'

        # RESTLESS state - need to channel energy
        if state == 'restless':
            if energy > ENERGY_HIGH_THRESHOLD:
                if stress < STRESS_LOW_THRESHOLD:
                    return 'physical_activity'
                else:
                    return 'light_tasks'
            else:
                return 'meditation'

        # FOCUSED state - capitalize on it
        if state == 'focused':
            if energy > ENERGY_HIGH_THRESHOLD and stress < STRESS_HIGH_THRESHOLD:
                if time_of_day == 'night':
                    return 'light_tasks'
                else:
                    return 'deep_work'
            else:
                return 'light_tasks'

        # CALM state - good baseline
        if state == 'calm':
            if energy > ENERGY_HIGH_THRESHOLD:
                return 'creative_work'
            elif time_of_day == 'night':
                return 'review'
            else:
                return 'planning'

        # MIXED state - need clarity
        if state == 'mixed':
            if intensity >= 4:
                return 'journaling'
            else:
                return 'short_walk'

        # NEUTRAL state - maintain status quo
        if state == 'neutral':
            if energy > ENERGY_HIGH_THRESHOLD:
                return 'light_tasks'
            else:
                return 'nothing_urgent'

        # Default fallback
        if stress > STRESS_HIGH_THRESHOLD:
            return 'breathing_exercise'
        elif energy < ENERGY_LOW_THRESHOLD:
            return 'rest'
        else:
            return 'nothing_urgent'

    def batch_decide(self, df, state_col='predicted_state', intensity_col='predicted_intensity',
                     stress_col='stress_level', energy_col='energy_level', time_col='time_of_day',
                     original_stress_col=None, original_energy_col=None):
        """
        Make decisions for a batch of samples

        Args:
            df: DataFrame with predictions and features
            state_col: Column name for predicted state
            intensity_col: Column name for predicted intensity
            stress_col: Column name for stress level
            energy_col: Column name for energy level
            time_col: Column name for time of day
            original_stress_col: Column name for original stress values (optional)
            original_energy_col: Column name for original energy values (optional)

        Returns:
            DataFrame with new columns: what_to_do, when_to_do
        """
        df = df.copy()

        decisions = df.apply(
            lambda row: self.decide(
                predicted_state=row[state_col],
                predicted_intensity=row[intensity_col],
                stress_level=row[stress_col],
                energy_level=row[energy_col],
                time_of_day=row[time_col],
                original_stress=row[original_stress_col] if original_stress_col and original_stress_col in row else None,
                original_energy=row[original_energy_col] if original_energy_col and original_energy_col in row else None
            ),
            axis=1
        )

        df['what_to_do'] = [d[0] for d in decisions]
        df['when_to_do'] = [d[1] for d in decisions]

        return df


class SupportiveMessageGenerator:
    """
    Generate empathetic, supportive messages based on emotional state
    """

    def __init__(self):
        self.templates = {
            'overwhelmed': [
                "It sounds like you're carrying a lot right now. {action} might help you find some relief.",
                "When things feel heavy, it's okay to pause. {action} could give you the space you need.",
                "You're dealing with a lot. {action} can help you process what you're feeling."
            ],
            'restless': [
                "Your mind seems busy. {action} might help you channel that energy.",
                "It's okay to feel scattered. {action} could help you find focus.",
                "When thoughts are racing, {action} can help bring some clarity."
            ],
            'focused': [
                "You're in a good place to make progress. {action} can help you use this clarity.",
                "Your mind seems clear right now. {action} could be valuable while you're here.",
                "This is a good window. {action} might help you move forward."
            ],
            'calm': [
                "You seem settled. {action} could help you maintain this peaceful state.",
                "It's nice to feel grounded. {action} might deepen this sense of ease.",
                "You're in a calm space. {action} can help you make the most of it."
            ],
            'mixed': [
                "It sounds like you're feeling two things at once. {action} might help bring some clarity.",
                "Mixed emotions are okay. {action} could help you understand what you need.",
                "When feelings overlap, {action} can help you sort through them."
            ],
            'neutral': [
                "You seem steady. {action} could be a gentle next step.",
                "It's okay to feel neutral. {action} might be a good way to continue your day.",
                "You're in an even place. {action} can help you move forward."
            ]
        }

    def generate_message(self, state, activity):
        """
        Generate a supportive message

        Args:
            state: Emotional state
            activity: Recommended activity

        Returns:
            Supportive message string
        """
        if state not in self.templates:
            state = 'neutral'

        # Select template (use first one for consistency)
        template = self.templates[state][0]

        # Format activity
        action_text = activity.replace('_', ' ')

        message = template.format(action=action_text)

        return message
